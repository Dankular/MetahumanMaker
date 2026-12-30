"""Compile the editor bridge against a specific local Windows engine in a private host project."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'create_metahuman'))
import native_install

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--engine',type=Path,required=True,help='Unreal installation containing Engine/')
parser.add_argument('--work',type=Path,help='Dedicated empty or previously created test directory')
parser.add_argument('--jobs',type=int,default=2)
args=parser.parse_args()
version=native_install.engine_version(args.engine)
if version not in ((5,8),(5,9)):
    parser.error('Choose the installation containing Engine/Build/Build.version for 5.8 or 5.9')
if not 1<=args.jobs<=16:
    parser.error('Expected 1 to 16 parallel compiler actions')
engine=args.engine.resolve()/'Engine'
minor='%d.%d'%version
lab=(args.work or root/'build'/('EditorBridge-'+minor)).resolve()
lab.mkdir(parents=True,exist_ok=True)
owner=lab/'maker-bridge-build.json'
identity=dict(engine=str(engine),root=str(root),version=minor)
if owner.is_file():
    if json.loads(owner.read_text())!=identity:
        parser.error('Use a separate scratch folder for this checkout and engine')
elif any(lab.iterdir()):
    parser.error('Choose an empty scratch directory')
else:
    owner.write_text(json.dumps(identity,indent=2))
plugin=root/'plugins/CreateMetaHumanBridge'
mod='MakerPortraitLab'
(lab/'Content').mkdir(exist_ok=True,parents=True)
src=lab/'Source'/mod
src.mkdir(exist_ok=True,parents=True)
target=lab/'Plugins/CreateMetaHumanBridge'
for name in ['CreateMetaHumanBridge.uplugin','Source']:
    p=plugin/name
    for original in ([p] if p.is_file() else p.rglob('*')):
        if original.is_file():
            dest=target/original.relative_to(plugin)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists() or dest.read_bytes()!=original.read_bytes():
                shutil.copyfile(original,dest)
def put(p,b):
    if not p.exists() or p.read_text()!=b:p.write_text(b,encoding='utf-8')
spec=dict(FileVersion=3,EngineAssociation=minor,Modules=[dict(Name=mod,Type='Editor',LoadingPhase='Default')],Plugins=[dict(Name=n,Enabled=True) for n in ('CreateMetaHumanBridge','PythonScriptPlugin','EditorScriptingUtilities','MetaHumanCharacter')])
uproject=lab/(mod+'.uproject')
put(uproject,json.dumps(spec,indent=2))
put(src/(mod+'.Build.cs'),'''using UnrealBuildTool;
public class MakerPortraitLab : ModuleRules
{
    public MakerPortraitLab(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
    }
}
''')
put(src/(mod+'.cpp'),'''#include "Modules/ModuleManager.h"
IMPLEMENT_MODULE(FDefaultModuleImpl, MakerPortraitLab)
''')
put(src.parent/(mod+'Editor.Target.cs'),'''using UnrealBuildTool;
public class MakerPortraitLabEditorTarget : TargetRules
{
    public MakerPortraitLabEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("MakerPortraitLab");
    }
}
''')
builds=sorted((engine/'Binaries/ThirdParty/DotNet').glob('*/win-x64/dotnet.exe'),
              key=lambda p:p.stat().st_mtime,reverse=True)
if not builds:
    parser.error('The Unreal installation does not include the bundled .NET SDK')
dotnet=builds[0]
ubt=engine/'Binaries/DotNET/UnrealBuildTool/UnrealBuildTool.dll'
env=dict(os.environ,DOTNET_CLI_HOME=str(lab),DOTNET_SKIP_FIRST_TIME_EXPERIENCE='1',DOTNET_CLI_TELEMETRY_OPTOUT='1',DOTNET_NOLOGO='1')
cmd=[dotnet,ubt,mod+'Editor','Win64','Development','-Project='+str(uproject),'-NoHotReloadFromIDE','-MaxParallelActions='+str(args.jobs),'-NoUBA','-Log='+str(lab/'build.log')]
subprocess.run(cmd,cwd=lab,env=env,check=True,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
if not native_install.matches(target,args.engine):
    raise RuntimeError('Built modules and editor have different build IDs')
dist=root/'dist'/('CreateMetaHumanBridge-UE'+minor)
destinations=[]
for file in target.rglob('*'):
    if not file.is_file():
        continue
    relative=file.relative_to(target)
    if (relative.parts[0]=='Source' or relative==Path('CreateMetaHumanBridge.uplugin') or
        (relative.parent==Path('Binaries/Win64') and relative.suffix in ('.modules','.dll'))):
        destinations.append(relative)
# Refuse to mix a new pair of modules with a stale plugin folder.
if dist.exists():
    extras={file.relative_to(dist) for file in dist.rglob('*') if file.is_file()}-set(destinations)
    if extras:raise RuntimeError('Different bridge files in '+str(dist))
for rel in destinations:
    dest=dist/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(target/rel,dest)
proof={p.as_posix():hashlib.sha256((dist/p).read_bytes()).hexdigest() for p in sorted(destinations)}
print(json.dumps(dict(path=str(dist),count=len(proof),editor=native_install.binary_manifest(engine)['BuildId'],
                      source=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest())))
