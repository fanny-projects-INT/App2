"""Arena (open field) video overlays: skeleton tracking and behaviour labels.

Pure functions (no Streamlit): used by the FastAPI backend and, until it is
removed, the legacy Streamlit app (which adds its own caching around them).
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd


OPENFIELD_SKELETON_CORE_POINTS = ("nose", "neck", "torso", "tail_base")


def load_openfield_skeleton_overlay(tracking_csv, file_size, modified_ns, fps):
    """Load a lightweight keypoint timeline in the clean video's coordinates."""
    tracking = pd.read_csv(tracking_csv, header=[0, 1, 2])
    if tracking.empty:
        return None
    scorer_names = {
        str(column[0]) for column in tracking.columns[1:]
        if len(column) >= 3
    }
    scorer = next(iter(scorer_names), None)
    if scorer is None:
        return None
    effective_fps = max(float(fps or 25.0), 1.0)
    # Twenty samples per second are enough for smooth interpolation in the
    # browser and keep the payload small for long recordings.
    step = max(1, int(round(effective_fps / 20.0)))
    sample_indices = np.arange(0, len(tracking), step, dtype=int)
    frame_column = tracking.columns[0]
    frame_numbers = pd.to_numeric(tracking[frame_column], errors="coerce")
    sampled_frames = frame_numbers.iloc[sample_indices].to_numpy(dtype=float)
    fallback_frames = sample_indices.astype(float)
    sampled_frames = np.where(np.isfinite(sampled_frames), sampled_frames, fallback_frames)

    points = {}
    bodyparts = sorted({str(column[1]).lower() for column in tracking.columns[1:]})
    for bodypart in bodyparts:
        lookup = {
            str(column[2]).lower(): column
            for column in tracking.columns
            if str(column[0]) == scorer and str(column[1]).lower() == bodypart
        }
        if "x" not in lookup or "y" not in lookup:
            continue
        x_values = pd.to_numeric(tracking[lookup["x"]], errors="coerce").to_numpy(dtype=float)
        y_values = pd.to_numeric(tracking[lookup["y"]], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x_values) & np.isfinite(y_values)
        if "likelihood" in lookup:
            likelihood = pd.to_numeric(
                tracking[lookup["likelihood"]], errors="coerce"
            ).to_numpy(dtype=float)
            valid &= likelihood >= .35
        sampled = []
        for index in sample_indices:
            sampled.append(
                [round(float(x_values[index]), 2), round(float(y_values[index]), 2)]
                if valid[index] else None
            )
        points[bodypart] = sampled
    if not points:
        return None
    return {
        "fps": effective_fps,
        "frames": sampled_frames.astype(int).tolist(),
        "points": points,
        "corePoints": list(OPENFIELD_SKELETON_CORE_POINTS),
    }


def build_openfield_video_overlay_html(payload, overlay_id):
    """Attach a transparent skeleton canvas to the Streamlit video above it."""
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    overlay_token = json.dumps(str(overlay_id))
    return f"""
    <!doctype html><html><head><meta charset="utf-8"><style>
      html,body{{margin:0;width:1px;height:1px;overflow:hidden;background:transparent}}
    </style></head><body><script>
      const D={data_json}, TOKEN={overlay_token};
      const parentDoc=window.parent.document;
      const oldBuffer=window.parent.__arenaVideoBuffer;
      if(oldBuffer){{
        if(oldBuffer.xhr&&oldBuffer.loading)oldBuffer.xhr.abort();
        if(oldBuffer.objectUrl)URL.revokeObjectURL(oldBuffer.objectUrl);
        window.parent.__arenaVideoBuffer=null;
      }}
      let canvas=null,ctx=null,video=null,lastDraw='',lastSize='';
      const finite=p=>p&&Number.isFinite(p[0])&&Number.isFinite(p[1]);
      function cleanup(){{if(canvas)canvas.remove();canvas=null;ctx=null}}
      function findVideo(){{
        const videos=[...parentDoc.querySelectorAll('video')].filter(v=>v.isConnected);
        video=videos.length?videos[videos.length-1]:null;
        if(video)video.preload='auto';
        return video;
      }}
      function ensureCanvas(){{
        if(!video&&!findVideo())return false;
        if(canvas&&canvas.isConnected)return true;
        parentDoc.querySelectorAll('canvas[data-arena-skeleton]').forEach(node=>node.remove());
        parentDoc.querySelectorAll('div[data-arena-video-loader]').forEach(node=>node.remove());
        canvas=parentDoc.createElement('canvas');canvas.dataset.arenaSkeleton=TOKEN;
        Object.assign(canvas.style,{{position:'fixed',pointerEvents:'none',zIndex:'1000',display:'none'}});
        parentDoc.body.appendChild(canvas);ctx=canvas.getContext('2d');return true;
      }}
      function schedule(){{
        if(video&&!video.paused&&typeof video.requestVideoFrameCallback==='function')
          video.requestVideoFrameCallback(()=>draw());
        else requestAnimationFrame(draw);
      }}
      function sample(name,index,q){{
        const series=D.points[name],a=series?.[index];if(!finite(a))return null;
        const b=series?.[Math.min(index+1,series.length-1)];
        if(!finite(b))return a;return[a[0]+(b[0]-a[0])*q,a[1]+(b[1]-a[1])*q];
      }}
      function sampleIndex(t){{
        const frame=t*D.fps,frames=D.frames;let lo=0,hi=frames.length-1;
        while(lo<hi){{const mid=Math.ceil((lo+hi)/2);if(frames[mid]<=frame)lo=mid;else hi=mid-1}}
        const next=Math.min(lo+1,frames.length-1),span=Math.max(1,frames[next]-frames[lo]);
        return[lo,Math.max(0,Math.min(1,(frame-frames[lo])/span))];
      }}
      function resize(rect){{
        const key=[rect.width,rect.height,window.parent.devicePixelRatio].join(':');
        canvas.style.left=rect.left+'px';canvas.style.top=rect.top+'px';
        canvas.style.width=rect.width+'px';canvas.style.height=rect.height+'px';
        if(key===lastSize)return false;lastSize=key;
        const d=Math.min(window.parent.devicePixelRatio||1,2);
        canvas.width=Math.max(1,Math.round(rect.width*d));canvas.height=Math.max(1,Math.round(rect.height*d));
        ctx.setTransform(d,0,0,d,0,0);return true;
      }}
      function draw(){{
        if(!ensureCanvas()){{schedule();return}}
        if(!video.isConnected){{cleanup();video=null;schedule();return}}
        const frame=window.frameElement,visible=frame&&frame.offsetParent!==null;
        const rect=video.getBoundingClientRect();
        if(!visible||rect.width<2||rect.height<2){{canvas.style.display='none';schedule();return}}
        canvas.style.display='block';const resized=resize(rect);
        const t=video.currentTime||0,drawKey=[t,video.videoWidth,video.videoHeight].join(':');
        if(drawKey===lastDraw&&!resized){{schedule();return}}lastDraw=drawKey;
        ctx.clearRect(0,0,rect.width,rect.height);
        const vw=video.videoWidth||1000,vh=video.videoHeight||1000;
        const scale=Math.min(rect.width/vw,rect.height/vh),ox=(rect.width-vw*scale)/2,oy=(rect.height-vh*scale)/2;
        const [index,q]=sampleIndex(t),mapped={{}};
        Object.keys(D.points).forEach(name=>{{const p=sample(name,index,q);if(p)mapped[name]=[ox+p[0]*scale,oy+p[1]*scale]}});
        const core=new Set(D.corePoints);
        Object.entries(mapped).forEach(([name,p])=>{{
          const isCore=core.has(name);
          ctx.fillStyle=isCore?'rgba(255,220,38,.98)':'rgba(38,151,255,.96)';
          ctx.beginPath();ctx.arc(p[0],p[1],isCore?Math.max(4,7.2*scale):Math.max(2.5,4.5*scale),0,Math.PI*2);ctx.fill();
        }});
        schedule();
      }}
      window.addEventListener('pagehide',cleanup);window.addEventListener('beforeunload',cleanup);
      requestAnimationFrame(draw);
    </script></body></html>
    """


OPENFIELD_BEHAVIOR_COLORS = {
    "Static": "#6C7890",
    "Walking": "#4D9FC7",
    "Running": "#2B7FA8",
    "Rearing": "#80639A",
    "Wall Rearing": "#B06A9A",
    "Grooming": "#4F9D7D",
    "Freezing": "#D99A48",
}


def load_openfield_behavior_sidecar(csv_path, file_size, modified_ns, fps):
    frame = pd.read_csv(csv_path)
    if frame.empty or "frame" not in frame or "label" not in frame:
        return None
    labels = frame["label"].astype(str).str.strip()
    if "motion_state" in frame:
        labels = labels.mask(
            labels.str.casefold().eq("background"),
            frame["motion_state"].astype(str).str.strip().str.title(),
        )
    labels = labels.str.replace("_", " ", regex=False).str.title()
    timeline = pd.DataFrame({
        "frame": pd.to_numeric(frame["frame"], errors="coerce"),
        "label": labels,
        "score": pd.to_numeric(frame.get("score"), errors="coerce"),
    }).dropna(subset=["frame", "label"]).sort_values("frame")
    if timeline.empty:
        return None
    timeline["frame"] = timeline["frame"].astype(int)
    timeline["score_step"] = (timeline["score"] * 100).round()
    timeline["run"] = (
        timeline["label"].ne(timeline["label"].shift())
        | timeline["score_step"].ne(timeline["score_step"].shift())
    ).cumsum()
    runs = timeline.groupby("run", as_index=False).agg(
        start_frame=("frame", "min"), end_frame=("frame", "max"),
        label=("label", "first"), score=("score_step", "first"),
    )
    effective_fps = max(float(fps or 25.0), 1.0)
    summary = (
        timeline["label"].value_counts(normalize=True).mul(100)
        .rename_axis("label").reset_index(name="percent")
    )
    return {
        "runs": [
            {
                "start": round(float(row.start_frame) / effective_fps, 3),
                "end": round(float(row.end_frame + 1) / effective_fps, 3),
                "label": str(row.label),
                "score": int(row.score) if pd.notna(row.score) else None,
            }
            for row in runs.itertuples(index=False)
        ],
        "summary": [
            {"label": str(row.label), "percent": round(float(row.percent), 1)}
            for row in summary.itertuples(index=False)
        ],
    }


def build_openfield_behavior_sidecar_html(payload):
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    colors_json = json.dumps(OPENFIELD_BEHAVIOR_COLORS, separators=(",", ":"))
    bars = "".join(
        f'<div class="bar-row"><span>{html.escape(item["label"])}</span>'
        f'<div class="track"><i style="width:{item["percent"]:.1f}%;background:{OPENFIELD_BEHAVIOR_COLORS.get(item["label"], "#718094")}"></i></div>'
        f'<b>{item["percent"]:.1f}%</b></div>'
        for item in payload["summary"]
    )
    return f"""
    <!doctype html><html><head><meta charset="utf-8"><style>
      *{{box-sizing:border-box}}html,body{{margin:0;background:transparent;color:#223248;font-family:Inter,Segoe UI,sans-serif}}
      .panel{{height:520px;display:flex;flex-direction:column;gap:14px;padding:2px 0}}
      .live,.profile{{background:#F3F6F8;border-radius:15px}}
      .live{{height:108px;min-height:108px;padding:16px 22px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;transition:background .12s ease}}
      .eyebrow{{font-size:11px;font-weight:750;letter-spacing:.1em;color:#718094;margin-bottom:15px}}
      .current{{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:11px}}
      .pill{{color:#fff;font-size:29px;font-weight:750;line-height:1.05;text-shadow:0 1px 2px rgba(20,35,50,.16)}}
      .confidence{{font-size:12px;color:rgba(255,255,255,.86);white-space:nowrap}}
      .profile{{flex:1;padding:20px 24px;min-height:0}}
      .profile-body{{display:flex;flex-direction:column;justify-content:center;gap:13px;height:calc(100% - 28px)}}
      .bar-row{{display:grid;grid-template-columns:92px minmax(0,1fr) 43px;gap:10px;align-items:center;font-size:11px;color:#536477}}
      .bar-row>span{{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right}}
      .bar-row>b{{font-size:10px;font-weight:650;color:#718094;font-variant-numeric:tabular-nums}}
      .track{{height:13px;border-radius:7px;background:#E1E7EC;overflow:hidden}}
      .track i{{display:block;height:100%;min-width:2px;border-radius:7px}}
      @media(max-width:600px){{.panel{{height:auto}}}}
    </style></head><body><div class="panel">
      <div class="live" id="live"><div class="current"><span class="pill" id="pill">Ready</span><span class="confidence" id="confidence"></span></div></div>
      <div class="profile"><div class="eyebrow">SESSION PROFILE</div><div class="profile-body">{bars}</div></div>
    </div><script>
      const D={data_json}, COLORS={colors_json}, live=document.getElementById('live'), pill=document.getElementById('pill'), confidence=document.getElementById('confidence');
      let video=null,lastIndex=-1;
      function locateVideo(){{try{{const items=window.parent.document.querySelectorAll('video');video=items.length?items[items.length-1]:null}}catch(error){{video=null}}}}
      function indexAt(t){{let lo=0,hi=D.runs.length-1,best=0;while(lo<=hi){{const mid=(lo+hi)>>1;if(D.runs[mid].start<=t){{best=mid;lo=mid+1}}else hi=mid-1}}return best}}
      function update(){{if(!video||!video.isConnected)locateVideo();if(!video||!D.runs.length)return;const index=indexAt(video.currentTime||0);if(index===lastIndex)return;lastIndex=index;const item=D.runs[index];pill.textContent=item.label;live.style.background=COLORS[item.label]||'#718094';confidence.textContent=item.score===null?'':item.score+'% confidence'}}
      locateVideo();update();setInterval(update,100);
    </script></body></html>
    """
