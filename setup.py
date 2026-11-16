#!/usr/bin/env python3
"""
Setup script for PocketOption ML Bot
"""
from setuptools import setup, find_packages

with open('requirements.txt') as f:
    requirements = f.read().splitlines()

setup(
    name='pocketoption-ml-bot',
    version='1.0.0',
    description='Automated trading bot for PocketOption using Machine Learning and Technical Analysis',
    author='freeinc24',
    packages=find_packages(),
    install_requires=[
        'pandas>=1.3.0',
        'numpy>=1.21.0',
        'scikit-learn>=0.24.0',
        'joblib>=1.0.0',
        'python-dotenv>=0.19.0',
        'requests>=2.26.0',
    ],
    extras_require={
        'ta-lib': ['TA-Lib>=0.4.0'],
    },
    python_requires='>=3.8',
    entry_points={
        'console_scripts': [
            'pocketoption-bot=ai_po:main',
        ],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Financial and Insurance Industry',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
