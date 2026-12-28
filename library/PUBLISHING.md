# Publishing jev-urdu

Version 0.1.0 is the initial PyPI release:
[jev-urdu](https://pypi.org/project/jev-urdu/0.1.0/).
The steps below apply to later releases after incrementing the version.

1. Run the tests, build the artifacts, and check their metadata:

   ```bash
   python -m pytest
   python -m build
   python -m twine check dist/*
   ```

2. Optionally publish to TestPyPI first:

   ```bash
   python -m twine upload --repository testpypi dist/*
   ```

3. Upload the reviewed artifacts to PyPI:

   ```bash
   python -m twine upload dist/*
   ```

   When prompted, use `__token__` as the username and your PyPI API token as
   the password. Twine also supports credentials supplied through the
   environment. A Hugging Face token does not authenticate to PyPI.

4. Confirm installation from PyPI in a clean environment:

   ```bash
   python -m pip install jev-urdu==0.1.0
   python -c "import jev_urdu; print(jev_urdu.__version__)"
   ```

5. Update the Hugging Face model card and `library/` source mirror after the
   package is available. The legacy `jev_urdu.py` helper re-exports the
   installed package's API.

Before a later release, increment the version in `pyproject.toml` and
`src/jev_urdu/__init__.py`, and build into a fresh output directory. PyPI
does not allow replacing an already-uploaded version's files.
