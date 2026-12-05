# COMP3710-A1 migration audit

Checked on 5 December 2026 (Australia/Brisbane), against freshly fetched GitHub refs.

## Tracked files and history

- Source: https://github.com/Zeph1677/COMP3710-A1
- Source `main`: `13703d5b74add44b540e54afef57637f150484c8`.
- Archive directory: `COMP3710-A1-3d-unet-pelvic-mri-segmentation/`.
- Both Git trees equal `4107077165fa847b139c94bc55b985e33af98daa`.
  This verifies identical paths, file modes and Git objects for all 117 tracked
  files, including source code, tests, reports and original PR evidence.
- All 144 commits reachable from source `main` are retained in the archive's
  main history. The remote branch `archive/COMP3710-A1/main` also preserves
  the exact source tip.
- Source backup branch `backup/pre-pr68-portfolio-20261126`, at
  `ed0b97da92958e79866fc27f9ca1e0b4f574d867`, matches archive branch
  `archive/COMP3710-A1/backup/pre-pr68-portfolio-20261126` exactly and
  retains its 140 reachable commits.
- Annotated tag `archive/oasis-2d-easy-2026-10-15` is preserved under its
  original name. Its tag object is
  `283506ce4bd65d5cd61a40f29f508c4f7d7259ee`; its target commit is
  `c00bbb4a212e3e34a7701e1a7c04d3f9a2b11d4e`.
  The target was already reachable from the archive's main history; this audit
  additionally preserved the tag reference on GitHub.

## GitHub records and deletion implications

The source API returned no issues (including closed issues), pull requests,
releases, Actions runs or Actions artifacts. The source wiki Git URL was not
accessible, so no wiki content is claimed to have been verified or migrated.
The source had one star and no forks at audit time.

Deleting the source repository removes its public URL and its GitHub-specific
identity, including its star. The archive is private and does not provide a
public replacement. Retain a public archived repository if an accessible
portfolio or historical external link is required.

No source-repository URL was found in text files under the imported A1
directory. The root source manifest retains that URL as historical provenance.
External websites, bookmarks and third-party links were not comprehensively
audited and can still point to the source repository.

This audit covers remote tracked content and refs. It does not recover ignored
datasets, untracked files or former uncommitted local work, nor does it repeat
training or independently validate inherited experimental results. The former
standalone checkout at `E:/vscode/COMP3710-A1` was absent at audit time.

No repository deletion was performed by this audit.

## Archive branch cleanup

On 5 December 2026 the redundant `archive/` branch references were removed
after verifying that every branch tip was an ancestor of `main`, with zero
unique commits outside it. The branch checks above describe the pre-cleanup
state. All original commits remain reachable through `main`; former branch
names and exact tips are recorded in [the branch history manifest](archived-branch-history.json).
The original annotated historical tag remains available.
