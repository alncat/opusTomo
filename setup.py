from pathlib import Path
from runpy import run_path

from setuptools import setup


setup(
    name='opusdsd',
    version=run_path('cryodrgn/__init__.py')['__version__'],
    author='Zhenwei Luo, Fengyun Ni, Qinghua Wang, Jianpeng Ma',
    author_email='jpma@fudan.edu.cn',
    description='OPUS-ET: reconstruction and heterogeneity analysis for cryo-electron tomography',
    long_description=Path('README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    url='https://github.com/alncat/opusTomo',
    python_requires='>=3.9',
    # Keep the CUDA-specific builds in the Conda environments.
    install_requires=[
        'adjustText', 'healpy', 'matplotlib', 'monty', 'numpy', 'pandas',
        'scikit-learn', 'scipy', 'seaborn', 'starfile', 'torch>=1.10', 'tqdm',
        'umap-learn',
    ],
    extras_require={
        'notebook': ['notebook', 'plotly', 'anywidget', 'ipywidgets'],
    },
    packages=['cryodrgn', 'cryodrgn.commands', 'cryodrgn.analysis_scripts'],
    package_dir={'cryodrgn.analysis_scripts': 'analysis_scripts'},
    package_data={
        'cryodrgn': ['*.json', 'templates/*.ipynb'],
        'cryodrgn.analysis_scripts': ['*.sh'],
    },
    entry_points={
        'console_scripts': [
            'dsd=cryodrgn.__main__:main',
            'dsdsh=cryodrgn.analysis_scripts.__main__:main',
        ]
    },
    license='GNU GENERAL PUBLIC LICENSE Version 3',
    keywords='Computational biophysics, Cryoelectron tomography, Structural heterogeneity',
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Education',
        'Intended Audience :: Science/Research',
        'Operating System :: POSIX',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Bio-Informatics',
    ],
)
