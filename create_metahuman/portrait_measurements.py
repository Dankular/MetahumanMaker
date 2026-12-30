"""Paired exposure and process-local performance checks for the native portrait."""
import csv
from hashlib import sha256
import io
import math
from pathlib import Path
import subprocess
import uuid

import numpy as np

if __package__:
    from . import portrait_runtime as runtime
else:
    import portrait_runtime as runtime


def present_trace(payload, pid, *, budget_ms):
    """Report each swapchain separately. A missing GPU sample is not zero time."""
    if type(pid)!=int or pid<1:
        raise ValueError('Choose a running editor process')
    source = csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))
    columns = dict(frame_ms='MsBetweenPresents',gpu_ms='MsGPUTime',
                   gpu_busy_ms='MsGPUBusy',gpu_wait_ms='MsGPUWait')
    required = {'ProcessID','Application','SwapChainAddress',columns['frame_ms']}
    if not required<=set(source.fieldnames or ()):
        raise ValueError('Expected PresentMon timing columns')
    groups = {}
    for entry in source:
        if int(entry['ProcessID'])!=pid or entry['Application'].lower()!='unrealeditor.exe':
            raise ValueError('Capture must be filtered to one Unreal editor')
        chain = entry['SwapChainAddress']
        if not chain:
            raise ValueError('Unidentified presentation stream')
        rows = groups.setdefault(chain,[])
        frame = dict(frame=len(rows))
        for key,name in columns.items():
            raw = entry.get(name)
            if raw in (None,'','NA','N/A'):
                continue
            v = float(raw)
            if not math.isfinite(v) or v<0:
                raise ValueError('Invalid profiler measurement')
            frame[key] = v
        rows.append(frame)
    summaries = []
    for rows in groups.values():
        if len(rows)<2:
            continue
        summary = runtime._performance(dict(frames=rows,budget_ms=budget_ms))
        for name in ('gpu_busy_ms','gpu_wait_ms'):
            if all(name in r for r in rows):
                summary['metrics'][name]=runtime._stats(r[name] for r in rows)
            else:
                summary['missing'].append(name)
        summary.update(samples=len(rows), unavailable={k:[r['frame'] for r in rows if k not in r]
                       for k in columns}, source_rows=rows)
        summaries.append(summary)
    if not summaries:
        raise ValueError('No repeated Unreal presentations')
    return dict(schema=1,scope='editor presentation streams, including Slate and other viewport work',
                source=sha256(payload).hexdigest(),budget_ms=budget_ms,streams=summaries)


def time_editor(tool, pid, *, seconds=10, budget_ms=1000./30.):
    """Run an explicitly supplied local PresentMon executable. No elevation or input tracing."""
    if type(seconds)!=int or not 2<=seconds<=120 or type(pid)!=int or pid<=0:
        raise ValueError('Expected an editor PID and 2–120 seconds')
    path = Path(tool).resolve(strict=True)
    if not path.is_file():
        raise ValueError('Provide a local PresentMon console executable')
    args = [str(path),'--process_id',str(pid),'--session_name','Maker'+uuid.uuid4().hex,
            '--no_track_input','--qpc_time_ms','--output_stdout','--timed',str(seconds),
            '--terminate_after_timed']
    run = subprocess.run(args,capture_output=True,timeout=seconds+15,check=True,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    data = present_trace(run.stdout,pid,budget_ms=budget_ms)
    data['executable_sha256'] = sha256(path.read_bytes()).hexdigest()
    data['seconds']=seconds
    return data


def visibility_regions(captures, landmarks):
    """Measure direct display response to an isolated visibility layer in one lighting setup.

    Use separate image patches around observed facial features. A directional
    response must survive both controls and both candidates. This does not
    infer tissue thickness or separate direct from indirect light.
    """
    from scipy.ndimage import uniform_filter
    if len(captures)!=4:
        raise ValueError('Need two originals and two fitted frames')
    a = np.asarray(captures)
    if a.ndim!=3 or a.shape[0]!=4 or a.dtype!=np.uint8 or min(a.shape[1:])<128:
        raise ValueError('Expected equal size display luma frames')
    p = np.asarray(landmarks,dtype=float)
    if p.ndim!=2 or len(p)<468 or p.shape[1]<2 or not np.isfinite(p).all():
        raise ValueError('Expected measured face landmarks')
    span = math.dist(p[33,:2],p[263,:2])
    if not 75<=span<=a.shape[2]:
        raise ValueError('Insufficient eye resolution')
    radius = max(4,round(span*.035))
    blur = max(3,round(span*.005)*2+1)
    sites = {'alar.R':98, 'alar.L':327, 'nose':1, 'bridge':6, 'orbital.R':111,
             'orbital.L':340, 'cheek.R':205, 'cheek.L':425, 'upper_lip':0, 'lower_lip':17,
             'fold.R':216, 'fold.L':436, 'chin':199, 'jaw.R':150,'jaw.L':379}
    results = {}
    for name,i in sites.items():
        x,y = np.rint(p[i,:2]).astype(int)
        width = radius+blur
        if x-width<0 or y-width<0 or x+width>=a.shape[2] or y+width>=a.shape[1]:
            results[name] = dict(status='outside')
            continue
        patch = a[:,y-width:y+width+1,x-width:x+width+1].astype(np.float32)
        old,ref,new,repeat = uniform_filter(patch,size=(1,blur,blur))[:,blur:-blur,blur:-blur]
        noise = np.maximum(abs(ref-old),abs(repeat-new))
        floor = np.maximum(.25,noise*3.)
        low = np.minimum(new,repeat)-np.maximum(old,ref)
        high = np.maximum(new,repeat)-np.minimum(old,ref)
        darker, lighter = high < -floor, low > floor
        counts = int(darker.sum()),int(lighter.sum())
        results[name] = dict(status='observed',xy=[int(x),int(y)],pixels=int(low.size),
            darker=counts[0],lighter=counts[1],noise_p95=float(np.percentile(noise,95)),
            change_p95=float(np.percentile(abs(new-old),95)),
            floor_p95=float(np.percentile(floor,95)))
    return dict(units='display luma, 0 to 255',patch_radius_px=radius,
                filter_width_px=blur,regions=results,separated_lighting=False)
