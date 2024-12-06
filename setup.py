# setup.py
from setuptools import setup, find_packages

# Read requirements
with open("requirements.txt") as f:
    required = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="cognn",
    version="0.1.0",
    packages=find_packages(include=['cognn', 'cognn.*']),  # Explicitly include cognn packages
    install_requires=required,
    python_requires='>=3.9, <3.11',  # Specify Python version
    # Add more metadata
    author="Johannes Jones",
    description="Cooperative Graph Neural Networks",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    classifiers=[
        "Programming Language :: Python :: 3.9",
        "Operating System :: OS Independent",
    ],
)