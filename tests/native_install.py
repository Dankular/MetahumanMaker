"""The chosen bridge must belong to this editor build."""
import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'create_metahuman'))
import native_install as host


class NativeEditorTests(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.unreal=self.root/'selected'
        (self.unreal/'Engine/Build').mkdir(parents=True)
        (self.unreal/'Engine/Build/Build.version').write_text(json.dumps(dict(MajorVersion=5,MinorVersion=9)))
        self.generate(self.unreal/'Engine','543')

    def generate(self,path,build):
        directory=path/'Binaries/Win64'
        directory.mkdir(parents=True,exist_ok=True)
        names=['CreateMetaHumanBridge','CreateMetaHumanRuntime']
        files={key:'UnrealEditor-'+key+'.dll' for key in names}
        (path/'CreateMetaHumanBridge.uplugin').write_text(json.dumps(dict(Modules=[dict(Name=k) for k in names])))
        (directory/'UnrealEditor.modules').write_text(json.dumps(dict(BuildId=build,Modules=files)))
        for file in files.values():
            (directory/file).touch()

    def test_patch_mismatch_then_matching_sibling(self):
        bad=self.root/'dist/CreateMetaHumanBridge-UE5.9'
        self.generate(bad,'123')
        self.assertFalse(host.matches(bad,self.unreal))
        self.assertFalse(host.discover(self.unreal,[self.root]).is_dir())
        other=self.root/'separate'
        good=other/'dist/CreateMetaHumanBridge-UE5.9'
        self.generate(good,'543')
        self.assertEqual(host.discover(self.unreal,[self.root,other]),good)
        (good/'Binaries/Win64/UnrealEditor-CreateMetaHumanRuntime.dll').unlink()
        self.assertFalse(host.matches(good,self.unreal))

    def test_wrong_version_directory(self):
        self.generate(self.root/'dist/CreateMetaHumanBridge-UE5.8','543')
        self.assertFalse(host.discover(self.unreal,[self.root]).is_dir())


if __name__=='__main__':
    unittest.main()
