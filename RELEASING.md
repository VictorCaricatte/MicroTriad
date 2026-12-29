# Releasing MicroTriad

Steps for maintainers. The workflows do the building and publishing; the
one-time setup below links them to GitHub Pages, PyPI and Zenodo. No API token
is created or stored at any point: PyPI trusts the release workflow of this
repository directly (trusted publishing).

In what follows, `<owner>` is the GitHub account or organization that owns the
repository and `<repo>` its name.

## One-time setup

### 1. GitHub Pages (documentation site)

GitHub Pages needs a public repository, or a paid plan for a private one.

The Docs workflow always builds the site in strict mode; it deploys only when
the repository variable `PAGES_ENABLED` is `true`.

1. Settings > Pages > Build and deployment > Source: **GitHub Actions**.
2. Settings > Secrets and variables > Actions > Variables: add
   `PAGES_ENABLED` with the value `true`.
3. Actions > Docs > Run workflow (or push a change under `docs/`).
4. The site is published at `https://<owner>.github.io/<repo>/`.

### 2. PyPI and TestPyPI (trusted publishing)

1. Create the two environments under Settings > Environments: `pypi` and
   `testpypi`. For `pypi`, add yourself as a required reviewer, so that every
   upload to PyPI waits for an approval.
2. On <https://pypi.org/manage/account/publishing/> add a **pending publisher**:
   - PyPI project name: `microtriad`
   - Owner: `<owner>`; Repository name: `<repo>`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. Do the same on <https://test.pypi.org/manage/account/publishing/>, with the
   environment `testpypi`.

### 3. Zenodo (DOI), optional

Zenodo archives each GitHub release and gives it a DOI. It reads the authors,
title and licence from `CITATION.cff`. Zenodo only archives releases
published after the switch below, so this step can wait: if a journal article
is planned, switch it on when the journal asks for an archived version (most
software journals do so at acceptance) and publish a release then.

1. Sign in to <https://zenodo.org> with GitHub.
2. Account > GitHub: switch the repository **on** (the repository must be
   public). This must happen before the release that should get a DOI is
   published.

## Each release

1. Make sure CI is green on `main` (Actions > CI), including the daily run
   with the slow statistical tests.
2. Set the version in `pyproject.toml` and `CITATION.cff` (`version` and
   `date-released`); move the entries under `[Unreleased]` in
   `CHANGELOG.md` to a new section `[x.y.z] - DD-MM-YYYY`. Commit and push.
3. Dry run on TestPyPI: Actions > Release > Run workflow. Then, in a fresh
   environment:

   ```bash
   python -m venv /tmp/mt && . /tmp/mt/bin/activate
   pip install --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ microtriad
   microtriad --version
   ```

   TestPyPI refuses a second upload of the same version: to repeat the dry
   run, bump to a `.postN` or `rcN` version first.
4. Create the release: Releases > Draft a new release, tag `vx.y.z` (it must
   match the version in `pyproject.toml`; the workflow checks it), target
   `main`, notes from the changelog. Publishing it starts the upload to PyPI,
   which waits for the approval of the `pypi` environment.
5. After the upload:
   - If Zenodo is switched on, it creates the DOI within a few minutes. Add it to `CITATION.cff`
     (`doi:`) and to the Citation section of `README.md`; for the first
     release, use the concept DOI, which always resolves to the latest
     version.
   - Bioconda: fill in the version and the sha256 of the sdist in
     `packaging/bioconda/meta.yaml` and open a pull request to
     `bioconda/bioconda-recipes` (see the comment at the top of that file).
   - Docker: rebuild both images from the tag
     (`packaging/docker/Dockerfile` and `Dockerfile.qiime2`).
6. Open the next development cycle: version `x.y.(z+1).dev0` and an empty
   `[Unreleased]` section.
