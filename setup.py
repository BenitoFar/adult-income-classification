from setuptools import setup, find_packages

setup(
    name='benito_farina_testdatascience_1',
    version='0.1.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[],
    author='Benito-Farina',
    description='Adult Income Classification Data Science Project',
    include_package_data=True,
)
