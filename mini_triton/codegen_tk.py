"""mini_triton/codegen_tk.py

IR -> MSL lowering pass that walks the typed SSA IR defined in
``mini_triton/ir.py`` and emits Metal Shading Language borrowing operation
semantics from the ThunderMittens submodule (``ThunderMittens/``).

Design notes
------------
Parallelism hierarchy (Triton -> Metal -> ThunderMittens):

* One Triton *program* (``tl.program_id`` / ``grid``) == one Metal
  *threadgroup*. Lowered to ``threadgroup_position_in_grid`` and launched
  with ``dispatchThreadgroups``. This matches how ThunderMittens launches
  one cooperative group per output tile.
* Threads *within* a program (``tl.arange(0, BLOCK)`` element) == one Metal
  *thread* within the threadgroup. Lowered to ``thread_index_in_threadgroup``
  with ``threadsPerThreadgroup == BLOCK``. A 32-thread subset of these is a
  Metal SIMD-group, which is ThunderMittens' ``warp`` level
  (``ops/warp/...``); the whole threadgroup is ThunderMittens' ``group``
  level (``ops/group/...``).
* Intra-warp reduction uses ``simd_sum`` / ``shfl_down_sync`` (cf.
  ``ops/warp/register/vec/reductions.metal`` and
  ``ops/warp/register/tile/reductions.metal``).
* Cross-warp (threadgroup-wide) reduction stages partials through
  ``threadgroup`` scratch + ``threadgroup_barrier`` (cf.
  ``ops/group/shared/tile/reductions.metal``). The ``mt_block_sum`` helper
  in ``runtime_msl.py`` is exactly this two-level pattern.

Per-node lowering (each ``IRNode`` -> Metal op):

* ``ProgramIdOp``      -> ``threadgroup_position_in_grid.{x,y,z}``
* ``MakeRangeOp``      -> ``thread_index_in_threadgroup + start``
* ``AddPtrOp``         -> ``base_ptr + offset`` (ThunderMittens global-layout
  coordinate resolution, cf. ``ops/warp/memory/tile/global_to_register``)
* ``TileLoadOp``       -> masked ternary ``mask ? *ptr : other`` /
  plain ``*ptr`` (per-lane load, cf. ``mittens::load``)
* ``TileBinOp`` (+-*/) -> ``mittens::base_ops::{sum,sub,mul,div}::op<T>``
  (borrowed verbatim in spirit from ``include/common/base_ops.metal``);
  comparisons fall back to plain MSL operators (ThunderMittens has no
  comparison base_op).
* ``TileStoreOp``      -> ``if (mask) *ptr = val`` (cf. ``mittens::store``)
* ``TileSliceViewOp``  -> pointer + row-major linear offset
* ``ConstantOp``       -> literal
"""

from __future__ import annotations

from mini_triton.ir import (
    AddPtrOp,
    ConstantOp,
    IRNode,
    MakeRangeOp,
    ProgramIdOp,
    TileBinOp,
    TileLoadOp,
    TileSliceViewOp,
    TileStoreOp,
    Value,
)
from mini_triton.runtime_msl import MSL_BASE_HEADER, MSL_REDUCTION_HEADER

# ---------------------------------------------------------------------------
# ThunderMittens-borrowed ops.
#
# Minimal, self-contained excerpt of ThunderMittens'
# include/common/base_ops.metal (mittens::base_ops::{sum,sub,mul,div}).
# Kept scalar-only on purpose: mini_triton lowers one element per Metal
# thread, so per-thread scalar base_ops are the correct level (the full
# ThunderMittens tile/vector templates lower whole tiles per warp/group).
# ---------------------------------------------------------------------------
TK_BASE_OPS_HEADER = """// Borrowed from ThunderMittens/include/common/base_ops.metal (scalar subset).
namespace mittens { namespace base_ops {
template<typename T> struct sum { static inline T op(const thread T &a, const thread T &b) { return a + b; } };
template<typename T> struct sub { static inline T op(const thread T &a, const thread T &b) { return a - b; } };
template<typename T> struct mul { static inline T op(const thread T &a, const thread T &b) { return a * b; } };
template<typename T> struct div { static inline T op(const thread T &a, const thread T &b) { return a / b; } };
}} // mittens::base_ops
"""

# TileBinOp symbol -> ThunderMittens base_ops struct name.
TK_BINOP_MAP = {
    "+": "sum",
    "-": "sub",
    "*": "mul",
    "/": "div",
}

AXIS_SUFFIX = {0: "x", 1: "y", 2: "z"}


def _sanitize(name: str) -> str:
    """Turn an SSA name like ``%offsets`` into a valid MSL identifier."""
    s = name.lstrip("%").replace("%", "")
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in s)
    if out and out[0].isdigit():
        out = "v_" + out
    return out or "v"


class IRMSLVisitor:
    """Walks a flat ``list[IRNode]`` and emits ThunderMittens-style MSL."""

    def __init__(self, kernel_arg_names: list[str], constexpr_values: dict | None = None):
        self.env: dict[str, str] = {}
        for n in kernel_arg_names:
            self.env[f"%{n}"] = n
        self.constexpr_values = dict(constexpr_values or {})
        self.lines: list[str] = []
        self.uses_reduction = False
        self.uses_tk_ops = False
        self.covered: list[str] = []

    # -- operand resolution -------------------------------------------------
    def lookup(self, v: Value) -> str:
        if v.is_constexpr:
            if isinstance(v.constant_val, bool):
                return "true" if v.constant_val else "false"
            return str(v.constant_val)
        if v.name in self.env:
            return self.env[v.name]
        # Kernel-arg Value not pre-registered (defensive): strip the sigil.
        if v.name.startswith("%"):
            return _sanitize(v.name)
        return v.name

    def define(self, v: Value) -> str:
        msl = _sanitize(v.name)
        self.env[v.name] = msl
        return msl

    # -- driver --------------------------------------------------------------
    def visit_nodes(self, nodes: list[IRNode]) -> str:
        for node in nodes:
            handler = f"visit_{type(node).__name__}"
            fn = getattr(self, handler, None)
            if fn is None:
                raise NotImplementedError(f"IRMSLVisitor has no lowering for {type(node).__name__}")
            fn(node)
        return "\n    ".join(self.lines)

    # -- per-node lowerings ---------------------------------------------------
    def visit_ProgramIdOp(self, op: ProgramIdOp):
        self.covered.append("ProgramIdOp")
        dst = self.define(op.result)
        axis = AXIS_SUFFIX[op.axis]
        # Triton program == Metal threadgroup (see module docstring).
        self.lines.append(
            f"int {dst} = threadgroup_position_in_grid.{axis}; "
            f"// ProgramIdOp(axis={op.axis}): one Triton program = one Metal threadgroup"
        )

    def visit_MakeRangeOp(self, op: MakeRangeOp):
        self.covered.append("MakeRangeOp")
        dst = self.define(op.result)
        n = op.end - op.start
        # One element per thread: lane index + range start.
        # ThunderMittens equivalent: warp lane -> register-tile element
        # (ops/warp/register/...); here BLOCK<=1024 so threadgroup spans it.
        self.lines.append(
            f"int {dst} = thread_index_in_threadgroup + ({op.start}); "
            f"// MakeRangeOp({op.start}, {op.end}): tl.arange lane -> Metal thread "
            f"(extent {n} == threadsPerThreadgroup)"
        )

    def visit_ConstantOp(self, op: ConstantOp):
        self.covered.append("ConstantOp")
        dst = self.define(op.result)
        self.lines.append(f"auto {dst} = {op.value}; // ConstantOp")

    def visit_AddPtrOp(self, op: AddPtrOp):
        self.covered.append("AddPtrOp")
        dst = self.define(op.result)
        base = self.lookup(op.ptr)
        off = self.lookup(op.offsets)
        # Mirrors ThunderMittens global-layout coordinate resolution:
        # raw device pointer + per-lane linear offset.
        self.lines.append(
            f"auto {dst} = {base} + ({off}); "
            f"// AddPtrOp: device ptr + per-thread offset (cf. mittens global_to_register)"
        )

    def visit_TileSliceViewOp(self, op: TileSliceViewOp):
        self.covered.append("TileSliceViewOp")
        dst = self.define(op.result)
        src = self.lookup(op.source)
        # Row-major linear offset from static int offsets; dynamic (Value)
        # offsets resolve through the same env.
        terms = []
        for o in op.offsets:
            terms.append(self.lookup(o) if isinstance(o, Value) else str(o))
        off_expr = " + ".join(terms) if terms else "0"
        self.lines.append(
            f"auto {dst} = {src} + ({off_expr}); "
            f"// TileSliceViewOp shape={op.slice_shape}: row-major view -> ptr bump"
        )

    def visit_TileBinOp(self, op: TileBinOp):
        self.covered.append("TileBinOp")
        dst = self.define(op.result)
        lhs = self.lookup(op.lhs)
        rhs = self.lookup(op.rhs)
        dtype = op.result.type.msl_dtype
        if op.op in TK_BINOP_MAP:
            tk = TK_BINOP_MAP[op.op]
            self.uses_tk_ops = True
            # Borrowed ThunderMittens scalar base_op (see TK_BASE_OPS_HEADER).
            self.lines.append(
                f"{dtype} {dst} = mittens::base_ops::{tk}::op<{dtype}>({lhs}, {rhs}); "
                f"// TileBinOp('{op.op}') -> mittens::base_ops::{tk}"
            )
        else:
            # Comparisons (and bit ops): plain MSL, one per thread.
            self.lines.append(f"bool {dst} = ({lhs} {op.op} {rhs}); // TileBinOp('{op.op}') compare")

    def visit_TileLoadOp(self, op: TileLoadOp):
        self.covered.append("TileLoadOp")
        dst = self.define(op.result)
        ptr = self.lookup(op.ptr)
        dtype = op.result.type.msl_dtype
        if op.mask is not None:
            mask = self.lookup(op.mask)
            # Masked load must still produce a value per lane (select, not a
            # skipped read) -- same reasoning as ThunderMittens predicated
            # global_to_register loads.
            self.lines.append(
                f"{dtype} {dst} = ({mask} ? *({ptr}) : ({dtype})0); "
                f"// TileLoadOp masked (cf. mittens::load)"
            )
        else:
            self.lines.append(f"{dtype} {dst} = *({ptr}); // TileLoadOp (cf. mittens::load)")

    def visit_TileStoreOp(self, op: TileStoreOp):
        self.covered.append("TileStoreOp")
        ptr = self.lookup(op.ptr)
        val = self.lookup(op.value)
        if op.mask is not None:
            mask = self.lookup(op.mask)
            # A store is a pure side effect: predicating the statement is
            # correct (unlike loads, no value flows onward).
            self.lines.append(
                f"if ({mask}) {{ *({ptr}) = {val}; }} // TileStoreOp masked (cf. mittens::store)"
            )
        else:
            self.lines.append(f"*({ptr}) = {val}; // TileStoreOp (cf. mittens::store)")


def generate_msl_from_ir(
    kernel_name: str,
    ir_nodes: list[IRNode],
    arg_specs,
    constexpr_values: dict,
) -> str:
    """Lower flat IR to a complete Metal kernel string.

    ``arg_specs`` accepts either the ``list[ArgSpec]`` ABI form or the
    ``dict[name -> value]`` form from ``signature.build_signature`` (plus
    constexpr entries); only names + MSL declarations matter here.
    """
    # Normalise kernel-arg metadata for the signature emitter.
    if isinstance(arg_specs, dict):
        names = [k for k in arg_specs.keys() if k not in (constexpr_values or {})]
        decls = {}
        import torch

        for n in names:
            v = arg_specs[n]
            if isinstance(v, torch.Tensor):
                base = {torch.float32: "float", torch.float16: "half"}.get(v.dtype, "float")
                decls[n] = f"device const {base}*" if "out" not in n else f"device {base}*"
            elif isinstance(v, bool):
                decls[n] = "device const bool&"
            elif isinstance(v, int):
                decls[n] = "device const int&"
            elif isinstance(v, float):
                decls[n] = "device const float&"
            else:
                decls[n] = "device const float*"
        indices = {n: i for i, n in enumerate(names)}
    else:
        names = [s.name for s in arg_specs]
        decls = {s.name: s.msl_decl for s in arg_specs}
        indices = {s.name: s.index for s in arg_specs}

    visitor = IRMSLVisitor(names, constexpr_values)
    body = visitor.visit_nodes(ir_nodes)

    header = MSL_REDUCTION_HEADER if visitor.uses_reduction else MSL_BASE_HEADER
    tk_header = TK_BASE_OPS_HEADER if visitor.uses_tk_ops else ""
    shared_decl = (
        "    threadgroup float shared_sums[32];\n"
        if visitor.uses_reduction
        else ""
    )

    args = [f"{decls[n]} {n} [[buffer({indices[n]})]]" for n in names]
    args.append("uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]")
    args.append("uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]")
    if visitor.uses_reduction:
        args.append("uint simd_lane [[thread_index_in_simdgroup]]")
        args.append("uint simd_group [[simdgroup_index_in_threadgroup]]")
    sig = ",\n        ".join(args)

    return f"""{header}
{tk_header}
    kernel void {kernel_name}(
        {sig}
    ) {{
    {shared_decl}{body}
    }}
    """
