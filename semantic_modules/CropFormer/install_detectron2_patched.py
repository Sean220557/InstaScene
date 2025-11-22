#!/usr/bin/env python
import subprocess
import sys
import torch.utils.cpp_extension

# Monkey patch the CUDA version check to allow mismatch
original_check = torch.utils.cpp_extension._check_cuda_version
def patched_check(*args, **kwargs):
    print("Skipping CUDA version check...")
    return

torch.utils.cpp_extension._check_cuda_version = patched_check

# Now run setup.py develop
import os
os.chdir('/home/meta2/InstaScene/semantic_modules/CropFormer/detectron2')
exec(open('setup.py').read(), {'__name__': '__main__', '__file__': 'setup.py'})

