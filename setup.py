"""Setup script for Flash SDK."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="flash-sdk",
    version="0.1.0",
    author="Rohit",
    description="Streaming Multi-Tool AI Orchestration SDK",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rohit-harness1208/flash-sdk",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "openai>=1.50.0",
        "pandas>=2.0.0",
        "python-dotenv>=1.0.0",
        "elevenlabs>=1.0.0",
        "pyaudio>=0.2.11",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
)
