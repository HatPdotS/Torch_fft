#!/usr/bin/env python3
"""
Setup script for torch_fft_package.

This setup.py is kept for backward compatibility, but the package
configuration is primarily managed through pyproject.toml.
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "PyTorch-based crystallographic FFT operations"

# Read requirements from requirements.txt if it exists
def read_requirements(filename='requirements.txt'):
    requirements_path = os.path.join(os.path.dirname(__file__), filename)
    if os.path.exists(requirements_path):
        with open(requirements_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []

setup(
    name="torch_fft_package",
    version="0.1.0",
    author="Peter",
    author_email="",
    description="PyTorch-based crystallographic FFT operations",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your_username/torch_fft_package",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9.0",
        "numpy>=1.20.0",
        "gemmi>=0.5.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "flake8",
            "mypy",
            "sphinx",
            "sphinx-rtd-theme",
        ],
        "test": [
            "pytest>=6.0",
            "pytest-cov",
        ],
        "docs": [
            "sphinx",
            "sphinx-rtd-theme",
            "myst-parser",
        ],
    },
    keywords=["crystallography", "pytorch", "fft", "structure-factors", "electron-density"],
    project_urls={
        "Homepage": "https://github.com/your_username/torch_fft_package",
        "Repository": "https://github.com/your_username/torch_fft_package",
        "Documentation": "https://torch-fft-package.readthedocs.io/",
        "Bug Tracker": "https://github.com/your_username/torch_fft_package/issues",
    },
    include_package_data=True,
    zip_safe=False,
)
