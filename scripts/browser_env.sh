# source this before the demo tests on a machine without Chromium's system libraries
export CHROMIUM=$(find ~/.cache/ms-playwright/chromium_headless_shell-* -type f -name 'chrome-headless-shell' | tail -1)
export LD_LIBRARY_PATH=$PWD/data/external/libs/usr/lib/x86_64-linux-gnu
