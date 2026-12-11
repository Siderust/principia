# Contributing

## Commit messages and releases

Use [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) in English, with optional scopes. Use `!` and a `BREAKING CHANGE:` footer for incompatible changes. Put meaningful user-facing details in commit bodies and preserve them when squash merging.

Install the pinned development tool:

```sh
uv tool install commitizen==4.20.1
cz commit
```

PR titles must pass Commitizen. Preserve the validated title and useful body when squash merging.

Commitizen is the sole supported release-version and changelog generator. Do not edit release version fields or generated changelog sections by hand. Existing package publication workflows remain responsible for validation and distribution.

On an up-to-date, clean release branch based on main, with the full tag history:

```sh
cz bump --dry-run --check-consistency
cz bump --yes --check-consistency
```

Review the local release commit and generated tag, including the incremental changelog and Cargo.lock. Run the existing release checks before publishing. Do not push the tag until the exact release commit is integrated into main and validated. If the release PR is squash-merged, recreate the local tag on the validated merged commit using the tag name returned by `cz version --project --tag`. Push only that reviewed tag to trigger publication. No separate manual version or changelog process is supported.

Before 1.0, breaking changes bump the minor version; 1.0 requires an explicit release-policy decision.
