# Project Standards and Workflow

[中文](CONTRIBUTING.md) | [English](CONTRIBUTING.en.md)

This document records the unified standards for PyNetIM covering language, documentation, Git releases, C++ optimization, algorithm integration, and testing quality. New changes should follow these conventions to avoid repeated clarification and inconsistency.

## 1. Language Standards

### 1.1 English for All Code-Facing Text

- Comments, docstrings, exception messages, warnings, `print`, `logging`, `tqdm` descriptions, assertion messages, C++ exceptions, and `std::cerr` output must be written in English.
- Keep the following in English: identifiers, algorithm names, parameter names, exception classes, file paths, commands, URLs, paper titles, mathematical symbols, and Google-style docstring headings (`Args`, `Returns`, `Raises`, `Attributes`, `Note`, `Example`, `References`).
- Exception messages should state the concrete reason and relevant parameter values concisely so they are easy to locate; do not mix Chinese and English in error messages.
- Natural-language text in examples, tests, scripts, and configuration files follows the same rule.
- When changing code text, never change code logic, function signatures, placeholders, exception types, or test expectations.

### 1.2 Bilingual Chinese/English Markdown Documentation

- Project-level documentation must provide both Chinese and English versions. The Chinese file is primary, and the English version uses the `.en.md` suffix:
  - `README.md` ↔ `README.en.md`
  - `CHANGELOG.md` ↔ `CHANGELOG.en.md`
  - `changelog/vX.Y.Z.md` ↔ `changelog/vX.Y.Z.en.md`
  - `devlog/vX.Y.Z.md` ↔ `devlog/vX.Y.Z.en.md` (local internal use only, not tracked by Git)
  - `CONTRIBUTING.md` ↔ `CONTRIBUTING.en.md`
- Place the language switcher immediately after the first heading in every file:

```markdown
[中文](file.md) | [English](file.en.md)
```

- Update both Chinese and English versions together, keeping heading levels, tables, code blocks, commands, links, and version numbers consistent. English files must not contain Chinese except for the `中文` label in the switcher.

### 1.3 Comment Style

- Python, C++ bindings, and `.pyi` stubs use Google-style docstrings consistently, preserving the `Args` / `Returns` / `Raises` / `Attributes` / `Note` / `Example` / `References` structure.
- Comments should explain "why" and key constraints rather than restating code; keep comments, docstrings, and stubs in sync with implementation changes.

## 2. Documentation Build and gh-pages Release Workflow

### 2.1 Repository Boundaries

- `docs/` and its build artifacts are not tracked by Git on the `main` branch and remain ignored by `.gitignore`.
- The documentation site is published through a separate `gh-pages` branch; documentation sources live only in the local workspace for building.
- Local artifacts such as paper PDFs, `_build/`, caches, and weight files must not enter `main`.

### 2.2 Bilingual Documentation Site

- Chinese site sources live under `docs/`; English site sources live under `docs/en/`. The English site uses its own `conf.py` (`language = "en"`) and reuses `docs/_templates` and `docs/_static`.
- When adding or changing documentation pages, update the English counterpart under `docs/en/` and its `api/*.rst` entry in the same change.
- The Chinese site uses `docs/_ext/docstring_i18n.py` to replace English source docstrings with Chinese translations at build time. Translations are stored in `docs/_i18n/zh_docstrings.json`. Add translations when source docstrings change; missing entries fall back to English automatically.
- Both Chinese and English pages keep the language switcher button (`English` / `中文`) below the version selector. The version selector lists all historical versions and marks the latest version; older versions without English pages remain Chinese only.
- When adding an API module, update `docs/api/`, `docs/en/api/`, and the corresponding source module together.

### 2.3 Build and Deployment Workflow

1. Run from `docs/`:

```bash
./build_doc.sh 1.0.0 latest
```

2. The script must build the Chinese site, build the English site into `v1.0.0/en/`, preserve old version directories, update version selectors on every page, and create the root redirect page.
3. Verify that `_build/html/v1.0.0/index.html` and `_build/html/v1.0.0/en/index.html` exist, Chinese API pages show Chinese docstrings, English pages remain English, and the Sphinx build reports zero errors.
4. Publish with the existing deployment command when needed:

```bash
ghp-import -n -p -f _build/html
```

Do not automatically commit, push, or deploy to gh-pages unless explicitly requested by the user.

## 3. Git Tracking and Release Workflow

- Core source code, C++ headers and bindings, `.pyi` stubs, tests, examples, changelogs, project standards, and bilingual documentation must be tracked on `main`. Do not track `docs/`, `devlog/`, build artifacts, caches, weights, paper PDFs, or local development scripts.
- Before release, inspect the staging area and working tree: confirm no key files are missing, obsolete `src/pynetim/py` is not retained, and temporary files are not staged.
- Export a clean copy from the staging area to verify release completeness:

```bash
git checkout-index -a --prefix=/tmp/pynetim_clean_vX/
```

Rebuild the C++ extensions and run tests in the clean copy to confirm no required dependency was left uncommitted.

- Do not automatically run `git commit` or `git push` without explicit instruction; leave changes staged for review.
- Backward API compatibility is not required. Delete obsolete legacy modules directly instead of keeping compatibility shims.

### 3.1 Changelogs and Devlogs

- User-facing `CHANGELOG.md` / `changelog/vX.Y.Z.md` files record only user-visible additions, changes, fixes, performance improvements, and references. Internal items such as test scripts and remote GPU procedures must not be included.
- Internal testing, verification data, benchmark results, reverted experiments, and deployment checks belong in the local `devlog/vX.Y.Z.md`, with an English counterpart. `devlog/` is ignored by `.gitignore`, kept local only, and must not be committed or pushed.
- User-facing changelogs must include citation sources and references for every integrated algorithm.
- Bug fixes within the same unreleased version are consolidated under that version entry rather than split into temporary patch versions.

## 4. C++ Performance Optimization Workflow

- Establish a reproducible baseline first: fix graph size, edge weights, random seeds, and rounds; record before timings and outputs; run at least 3 times and use the median.
- Prioritize hot paths (RR sampling, diffusion simulation, graph construction/hash lookups, repeated allocations). Preserve RNG consumption order and algorithm semantics.
- Keep only optimizations with measured gains. Revert optimizations with no gain or regressions elsewhere, and document the reason in the devlog.
- After optimizing, verify:
  - outputs match the baseline exactly under the same random seeds;
  - unaffected paths such as standard IC/LT/SI/SIR show no notable regression;
  - all extensions are rebuilt and full tests, smoke checks, and randomized property checks pass;
  - regression tests are added for modified data structures and boundary behavior;
  - before/after timings, speedups, and reverted experiments are recorded in the devlog, and user-facing changelog performance entries are updated when appropriate.
- C++ exception messages, comments, and binding docstrings also follow the English standard. Header changes require a forced full extension rebuild.

## 5. Algorithm Integration and Research Standards

- Implement algorithms strictly according to their papers or official sources; do not substitute approaches that contradict the paper. Initial embeddings such as ToupleGDD follow the paper's method.
- New algorithms must not depend on `ndlib`; use PyNetIM's own diffusion models and implementation.
- Integrating an algorithm requires an implementation, unit tests, `.pyi` stubs, English Google-style docstrings, usage examples, and changelog citations/references.
- Algorithm evaluations and comparisons must use the same graph, seeds, diffusion model, and random seeds.

## 6. Testing and Quality Gates

- After changing Python, algorithm, evaluation, or embedding modules, run:

```bash
python -m pytest tests/ -q
```

- After changing C++ code, run:

```bash
python setup.py build_ext --inplace --force
python -m pytest tests/ -q
```

- GPU cases are skipped automatically without a GPU; run GPU tests on the remote GPU server and record results in the devlog, not in the user-facing changelog.
- Before release, verify at least: full pytest, full API smoke checks, randomized property checks, isolated wheel installation, clean staged export build/tests, and zero-error Sphinx build.
- After documentation or comment changes, run syntax checks and the corresponding build verification. Tests and scripts must not depend on undeclared third-party runtime dependencies.

## 7. Pre-Commit Checklist

- [ ] Errors, outputs, comments, and docstrings in code are English with no mixed Chinese
- [ ] Chinese/English Markdown documents are updated together with language switchers
- [ ] `docs/_i18n/zh_docstrings.json` is updated when source docstrings change
- [ ] New algorithms/fixes include tests and `.pyi` stubs
- [ ] User changelog and internal devlog are updated separately, with algorithm references
- [ ] `docs/`, `devlog/`, and build artifacts are not staged on `main`
- [ ] C++ optimizations have benchmark data and identical outputs under the same seeds
- [ ] Full tests pass and clean exported copy verification is completed when necessary
