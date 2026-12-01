"""Resolve study artifacts from immutable manifests recorded on the original Windows host."""
from pathlib import Path, PureWindowsPath


def artifact_path(root,recorded):
    root=Path(root).resolve()
    parts=PureWindowsPath(str(recorded)).parts
    if ".." in parts:
        raise ValueError(f"Parent traversal in recorded path: {recorded}")
    # The reconstruction and training manifests record absolute inputs and model outputs
    # below the study's work/ directory. The recorded host prefix is provenance.
    for index in range(len(parts)-2,-1,-1):
        if parts[index].lower() in {"work","outputs"}:
            resolved=root.joinpath(*parts[index:]).resolve()
            if resolved.is_relative_to(root):
                return resolved
    raise ValueError(f"Recorded path has no project artifact suffix: {recorded}")
