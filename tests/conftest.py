import os
import subprocess

# Needed so clang can find <Metal/Metal.h> / <Foundation/Foundation.h> when
# compiling the generated Objective-C++ harness via load_inline -- without
# this, every kernel launch fails at compile time. Runs once at collection,
# before any test actually launches a kernel. setdefault() so a manually-set
# CPATH (e.g. a different SDK) isn't clobbered.
_sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
os.environ.setdefault("CPATH", f"{_sdk_path}/usr/include")
