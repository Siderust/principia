# Contributing

Use English Conventional Commits for commits and PR titles. Fill in the organization PR template and preserve the PR title as the merge commit subject.

Run `git submodule update --init --recursive` and follow the [DevOps release guide](https://github.com/Siderust/DevOps/tree/v0.1.2#local-development-and-releases). Commitizen updates the version and changelog, and the shared hook synchronizes the lockfile. Preserve the Commitizen release commit when merging so the tag points to a commit on main.

The tag workflow uploads the crate and creates its GitHub Release when crates.io lists the version. To finalize an existing GitHub Release without uploading, dispatch from main with the original tag, the release commit SHA, and GitHub-release-only mode.
