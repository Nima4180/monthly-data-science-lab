# Local verification — January 1, 2027

- Core pipeline executed successfully using Python 3.12.16, with pinned core package versions. Real outputs of the fictional simulation are committed.
- `python -m unittest discover -s tests -v`: 13 tests passed, including end-to-end output generation.
- `python -m src.batch_demo --share 0.10`: scored 2,373 generated stress events, yielding a simulated queue of 237; no real claim outputs.
- Optional MLflow Skinny 3.8.1 integration executed with local file tracking; verified experiment artifact and metric directories were created. The transient local run store is not committed. File store enabled explicitly because it is deprecated in MLflow 3.x.
- Dockerfile and GitHub Actions workflow supplied for reproduction; Docker build not verified locally. CI status is separate and must be checked on the pull request.

The data are entirely synthetic; these are results of running the code, not measured insurance industry outcomes.
