"""Match Maker's Windows editor bridge to the selected Unreal build."""
import json
import os
from pathlib import Path


def engine_version(root):
    try:
        version = json.loads((Path(root) / 'Engine/Build/Build.version').read_text(encoding='utf-8-sig'))
        return int(version['MajorVersion']), int(version['MinorVersion'])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def engine_default():
    """Only sets the initial field for new scenes. Keep any existing selection."""
    common = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Epic Games'
    for version in ('5.9','5.8'):
        for folder in (common, Path.home() / 'Epic Games'):
            path = folder / ('UE_' + version)
            if engine_version(path) and (path/'Engine/Binaries/Win64/UnrealEditor.exe').is_file():
                return path.as_posix() + '/'
    return (common/'UE_5.8').as_posix() + '/'


def binary_manifest(root):
    return json.loads((Path(root)/'Binaries/Win64/UnrealEditor.modules').read_text(encoding='utf-8-sig'))


def matches(path, engine):
    """Match the exact build ID when available, including both runtime and editor DLLs."""
    path = Path(path)
    try:
        info = json.loads((path/'CreateMetaHumanBridge.uplugin').read_text(encoding='utf-8-sig'))
        built = binary_manifest(path)
        recorded = Path(engine)/'Engine/Binaries/Win64/UnrealEditor.modules'
        if recorded.is_file():
            selected = binary_manifest(Path(engine)/'Engine')
            if not selected.get('BuildId') or selected['BuildId'] != built.get('BuildId'):
                return False
        declared = {m['Name'] for m in info['Modules']}
        if 'CreateMetaHumanBridge' not in declared:
            return False
        for module in declared:
            filename = built['Modules'][module]
            if (not isinstance(filename,str) or Path(filename).name != filename
                    or not filename.endswith('.dll') or not (path/'Binaries/Win64'/filename).is_file()):
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def discover(engine, roots):
    version=engine_version(engine) or (5,8)
    folder='CreateMetaHumanBridge-UE%d.%d'%version
    choices=list(dict.fromkeys(Path(root)/'dist'/folder for root in roots))
    for candidate in choices:
        if matches(candidate,engine):
            return candidate
    # Do not let an old build accidentally pass an is_dir check at another call site.
    default=choices[0]
    return default/'missing-build' if default.exists() else default
