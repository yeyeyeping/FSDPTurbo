# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fsdp-turbo",
    version="0.1.0",
    author="Huawei Technologies Co., Ltd.",
    description="A high-performance and easy-to-use distributed training acceleration library",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://gitcode.com/Ascend/FSDPTurbo",
    packages=find_packages(include=["fsdp_turbo", "fsdp_turbo.*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.7.0",
        "torchvision",
        "pyyaml>=6.0",
        "transformers>=5.16.0,<=5.22.2",
        "safetensors>=0.4.0",
        "datasets>=2.14.0",
        "pillow>=9.0.0",
        "tiktoken",
    ],
    extras_require={
        "npu": [
            "torch_npu",
            "torchao-ascend",
            "triton_ascend>=3.2.2",
        ],
        "gpu": [
            "transformer-engine",
            "triton>=3.5.0",
        ],
        "fla": [
            "fla-core",
            "flash-linear-attention",
        ],
        "quant": [
            "torchao>=0.18.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    license="Apache-2.0",
)
