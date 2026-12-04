# Portfolio

Machine learning, AutoML and applied AI projects by Maksim Shchukin (Finland).

## Featured

### [AutoML Studio](https://github.com/MainTechAI/AutoML)

A no-code web app, desktop app and Python library for building classification and regression models you can trust. It started as my bachelor's thesis (2019–2020) and was rebuilt in 2026.

- **Benchmarked:** second of 14 systems on 55 AutoML Benchmark tasks at a 5-minute budget (behind AutoGluon), and significantly better than the other 12 (FLAML, LightAutoML, H2O, auto-sklearn, mljar, TPOT, TabPFN, TabICL and others), Holm-corrected. Runs were done on the CSC Roihu supercomputer ([results](https://github.com/MainTechAI/AutoML/blob/master/benchmarks/RESULTS.md)).
- **Honest evaluation:** leakage checks before training, a held-out test with confidence intervals, repeated cross-validation experiments with the corrected resampled t-test.
- **Search core (`automl_v2`):** a zero-shot portfolio learned on 100 OpenML datasets, Optuna TPE, stacking, parallel and time-aware trials, optional PyTorch networks on CPU or GPU.
- **Optional AI assistant** that works with Claude, GPT, Gemini or local models; data stays on your computer.
- **Shipped:** [PyPI package](https://pypi.org/project/automl-studio/) (`pip install "automl-studio[studio]"`), desktop builds for Windows, macOS and Linux, a [website](https://automl-lab.vercel.app/), and a [conda-forge recipe](https://github.com/conda-forge/staged-recipes/pull/35905) under review.
- **Research wiki:** articles on meta-learning for AutoML, tabular foundation models and Rashomon sets.

## Recent projects (2025–2026)

1. [Wayfinder](https://github.com/MainTechAI/Deep-Tech-Hackathon) - an ESP32 rover that searches for a phone by Wi-Fi signal strength, with a scanning sonar map shown in a browser mission console, a Python gateway and a Wokwi simulation of the whole data path. Built at the LUTES Deep Tech Hackathon (October 2026).
2. [AJOK](https://github.com/MainTechAI/AJOK) - driver attention and sleepiness monitoring with gaze estimation (L2CS-Net). Developed during Nokia's Unbreakable Connectivity [hackathon](https://new.ultrahack.org/hackathons/unbreakable-connectivity-hackathon/submissions/6737b9e22074bf0c135e2cb6).

## Earlier projects

1. [ANPR](https://github.com/MainTechAI/Portfolio/tree/master/Projects/ANPR) - a desktop application for automatic number-plate recognition.
2. [Master's thesis](https://github.com/MainTechAI/3D-point-cloud-semantic-segmentation) - 3D point cloud semantic segmentation using RandLA-Net.
3. [AutoML library comparison](https://github.com/MainTechAI/AutoML-comparison) - Jupyter notebooks written during my research.
4. [Gesture recognition](https://github.com/MainTechAI/Portfolio/tree/master/Projects/3D%20point%20cloud%20gestures%20recognition) - MATLAB scripts written for solving a 3D point cloud classification problem.
5. [ChemTox](https://github.com/MainTechAI/Portfolio/tree/master/Projects/ChemTox) - Jupyter notebooks written during my research.
6. [SMS Data Challenge 2019](https://github.com/MainTechAI/Portfolio/tree/master/Projects/SMS%20Data%20Challenge%202019) - Jupyter notebooks written during the contest.
7. [Ant Colony Optimization](https://github.com/MainTechAI/Ants) - the ant colony optimization algorithm applied to the travelling salesman problem.
8. [MobileGame](https://github.com/MainTechAI/Portfolio/tree/master/Projects/Mobile%20game) - a 4X mobile game made with Unity and C#.
9. [Assignments](https://github.com/MainTechAI/Assignments) - solutions to assignments from LUT and SUSU.

## Open-source contributions

- [conda-forge/staged-recipes#35905](https://github.com/conda-forge/staged-recipes/pull/35905) - conda-forge package for `automl-studio` (open).
