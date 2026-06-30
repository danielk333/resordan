import pathlib

import setuptools

HERE = pathlib.Path(__file__).resolve().parents[0]


setuptools.setup(
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
)
