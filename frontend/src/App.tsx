import { useEffect, useRef, useState } from 'react'
import { Activity, AlertTriangle, ArrowUpRight, Bell, CheckCircle2, ChevronDown, Clock3, FileVideo, Fingerprint, LayoutDashboard, Menu, Play, Scan, Shield, ShieldAlert, UploadCloud, Video, X } from 'lucide-react'

type Phase = 'idle' | 'ready' | 'processing' | 'complete'

type DetectionItem = { frame_number: number; timestamp_seconds: number; class_id: number; class_name: string; confidence: number; x1: number; y1: number; x2: number; y2: number }
type AnalysisJob = {
  id: string; video_id: string; status: string; message: string; progress: number;
  processed_frames: number; total_frames: number; detection_count: number;
  duration_seconds?: number | null; model_name?: string | null; error?: string | null;
  preview_url?: string | null; detections_truncated?: boolean;
  summary?: { frames_analyzed: number; total_detections: number; objects_by_class: Record<string, number>; model: string } | null;
  detections: DetectionItem[]
}
const API_BASE = ''
const formatSize = (bytes: number) => bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [phase, setPhase] = useState<Phase>('idle')
  const [progress, setProgress] = useState(0)
  const [apiMessage, setApiMessage] = useState('')
  const [apiError, setApiError] = useState('')
  const [analysis, setAnalysis] = useState<AnalysisJob | null>(null)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const classCounts = Object.entries(analysis?.summary?.objects_by_class || {}).sort((a, b) => b[1] - a[1])

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const chooseFile = (picked?: File) => {
    if (!picked) return
    if (!picked.type.startsWith('video/')) { alert('Please choose a video file.'); return }
    if (picked.size > 500 * 1024 * 1024) { alert('For this frontend demo, choose a video smaller than 500 MB.'); return }
    if (preview) URL.revokeObjectURL(preview)
    setFile(picked); setPreview(URL.createObjectURL(picked)); setPhase('ready'); setProgress(0); setApiError(''); setApiMessage(''); setAnalysis(null)
  }
  const analyze = async () => {
    if (!file || phase === 'processing') return
    setPhase('processing'); setProgress(2); setApiError(''); setApiMessage(''); setAnalysis(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const uploadResponse = await fetch(API_BASE + '/api/v1/videos', { method: 'POST', body: form })
      if (!uploadResponse.ok) {
        const detail = await uploadResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Video upload failed (' + uploadResponse.status + ')')
      }
      const uploaded = await uploadResponse.json() as { id: string; filename: string }
      setProgress(10)
      const analysisResponse = await fetch(API_BASE + '/api/v1/videos/' + encodeURIComponent(uploaded.id) + '/analysis', { method: 'POST' })
      if (!analysisResponse.ok) {
        const detail = await analysisResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not create analysis job (' + analysisResponse.status + ')')
      }
      const created = await analysisResponse.json() as AnalysisJob
      setAnalysis(created)
      let finished = created.status === 'completed'
      for (let attempt = 0; attempt < 600 && !finished; attempt += 1) {
        await new Promise(resolve => window.setTimeout(resolve, 1500))
        const statusResponse = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(created.id))
        if (!statusResponse.ok) throw new Error('Could not read analysis status (' + statusResponse.status + ')')
        const updated = await statusResponse.json() as AnalysisJob
        setAnalysis(updated)
        setProgress(Math.min(100, Math.round(updated.progress || 0)))
        if (updated.status === 'completed') {
          finished = true
          setPhase('complete')
          setApiMessage(updated.message || 'Object detection completed.')
        } else if (updated.status === 'failed') {
          throw new Error(updated.error || updated.message || 'Object detection failed.')
        }
      }
      if (!finished) {
        throw new Error('Analysis is still running. The job is saved; check its status again shortly.')
      }
      setPhase('complete')
      setProgress(100)
    } catch (error) {
      setApiError(error instanceof Error ? error.message : 'Could not connect to the Vision API.')
      setPhase('ready')
    }
  }
  const reset = () => { if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(''); setPhase('idle'); setProgress(0); setApiMessage(''); setApiError(''); setAnalysis(null); if (inputRef.current) inputRef.current.value = '' }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Scan size={21}/></div><div><strong>VISION</strong><span>BY BLACK SPACE</span></div></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav><a className="nav-item active"><LayoutDashboard size={17}/> Overview</a><a className="nav-item muted"><Video size={17}/> Video analysis <span className="soon">DEMO</span></a><a className="nav-item muted"><Shield size={17}/> Intelligence reports</a></nav>
      <div className="sidebar-bottom"><div className="system-card"><div className="system-top"><span className="pulse-dot"/> SYSTEM STATUS</div><strong>YOLO26n object detection</strong><small>CPU inference · Railway API</small></div><div className="profile"><div className="avatar">BS</div><div><strong>Black Space</strong><small>Vision workspace</small></div><ChevronDown size={15}/></div></div>
    </aside>

    <main className="main">
      <header className="topbar"><div className="breadcrumb"><span>Workspace</span><b>/</b><strong>Video analysis</strong></div><div className="top-actions"><span className="environment"><i/> LIVE API</span><button className="icon-button" aria-label="Notifications"><Bell size={18}/><em/></button><div className="top-avatar">BS</div><button className="mobile-menu" aria-label="Menu"><Menu/></button></div></header>
      <div className="content">
        <section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> VIDEO INTELLIGENCE</div><h1>Video analysis</h1><p>Upload recorded footage to inspect activity, movement and security events.</p></div><div className="heading-meta"><span className="live-indicator"/> PRIVATE WORKSPACE <span className="meta-divider"/> V 0.1.0</div></section>

        <div className="notice"><div className="notice-icon"><Activity size={17}/></div><div><strong>Object detection enabled</strong><span>Vision now analyses sampled video frames with a pretrained YOLO26n model. Results include object classes, confidence scores and bounding boxes. Tracking and threat assessment are separate upcoming capabilities.</span></div><button aria-label="Dismiss notice"><X size={16}/></button></div>

        <div className="workspace-grid">
          <section className="panel upload-panel">
            <div className="panel-heading"><div><div className="section-kicker">01 / SOURCE FOOTAGE</div><h2>Upload video</h2></div><span className="format-pill">MP4 · MOV · AVI · WEBM</span></div>
            {!file ? <div className={`dropzone ${dragging ? 'dragging' : ''}`} onDragOver={e=>{e.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);chooseFile(e.dataTransfer.files[0])}} onClick={()=>inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={e=>e.key==='Enter'&&inputRef.current?.click()}>
              <input ref={inputRef} type="file" accept="video/*,.mp4,.mov,.avi,.webm" hidden onChange={e=>chooseFile(e.target.files?.[0])}/>
              <div className="upload-icon"><UploadCloud size={25}/></div><h3>Drop your video here</h3><p>or <span>browse files</span> from your computer</p><small>Maximum file size: 500 MB</small>
            </div> : <div className="selected-file"><div className="file-icon"><FileVideo size={23}/></div><div className="file-info"><strong>{file.name}</strong><span>{formatSize(file.size)} · Ready to upload</span></div><button className="remove-file" onClick={reset} aria-label="Remove video"><X size={17}/></button></div>}
            {file && <div className="video-preview"><div className="preview-label"><span>VIDEO PREVIEW</span><span>LOCAL FILE</span></div><video ref={videoRef} src={preview} controls playsInline/><div className="video-foot"><span><CheckCircle2 size={14}/> Video loaded in browser</span><button onClick={()=>inputRef.current?.click()}>Replace video</button><input ref={inputRef} type="file" accept="video/*" hidden onChange={e=>chooseFile(e.target.files?.[0])}/></div></div>}
            <div className="upload-footer"><span><Shield size={14}/> Your selected video is uploaded to the Vision API when you start analysis.</span><span>SECURE BY DESIGN</span></div>
          </section>

          <section className="panel analysis-panel">
            <div className="panel-heading"><div><div className="section-kicker">02 / PROCESSING</div><h2>Object detection</h2></div><div className="status-tag"><span className={phase==='complete'?'green-dot':''}/>{phase==='processing'?'PROCESSING':phase==='complete'?'COMPLETE':phase==='ready'?'READY':'STANDBY'}</div></div>
            <div className="analysis-intro"><div className="scan-illustration"><Scan size={35}/><span/></div><div><strong>YOLO26n frame analysis</strong><p>Finds common objects in sampled frames and records their locations and confidence scores.</p></div></div>
            <div className="capability-list"><div><span className="cap-icon"><Fingerprint size={16}/></span><span>Object identification</span><small>YOLO26n ACTIVE</small></div><div><span className="cap-icon"><Activity size={16}/></span><span>Movement tracking</span><small>NEXT STAGE</small></div><div><span className="cap-icon"><ShieldAlert size={16}/></span><span>Threat assessment</span><small>NEXT STAGE</small></div></div>
            {phase==='processing' || phase==='complete' ? <div className="progress-wrap"><div className="progress-copy"><span>{phase==='complete'?'Object detection complete':(analysis?.message || 'Uploading video and starting detection...')}</span><strong>{progress}%</strong></div><div className="progress-track"><i style={{width:`${progress}%`}}/></div><small>{analysis?.processed_frames || 0} of {analysis?.total_frames || 0} sampled frames analysed · {analysis?.model_name || 'Preparing YOLO26n CPU model'}</small></div> : <div className="ready-hint"><Clock3 size={15}/><span>{file?'Video is ready. Start object detection when you are ready.':'Upload a video to start object detection.'}</span></div>}
            <button className="analyze-button" disabled={!file || phase==='processing'} onClick={analyze}><Play size={16} fill="currentColor"/>{phase==='complete'?'Analyse another video':'Start object detection'}<ArrowUpRight size={16}/></button>
            {apiError && <div className="completion-note error-note"><AlertTriangle size={16}/> {apiError}</div>}{phase==='complete' && <div className="completion-note"><CheckCircle2 size={16}/> {apiMessage || 'Video uploaded and analysis job created.'}</div>}
          </section>
        </div>

        <div className="results-heading"><div><div className="section-kicker">03 / INTELLIGENCE OUTPUT</div><h2>Analysis overview</h2></div><span className="sample-label">{analysis?.status === 'completed' ? 'DETECTION RESULTS' : analysis?.status === 'processing' ? 'DETECTION RUNNING' : 'AWAITING VIDEO'}</span></div>
        <div className="metric-grid"><div className="metric-card"><div className="metric-icon"><Scan size={17}/></div><span>Object detections</span><strong>{analysis?.detection_count ?? '—'}</strong><small>{analysis?.processed_frames ? 'Across ' + analysis.processed_frames + ' sampled frames' : 'No analysis run yet'}</small></div><div className="metric-card"><div className="metric-icon"><Activity size={17}/></div><span>Tracked entities</span><strong>—</strong><small>Tracking is next stage</small></div><div className="metric-card"><div className="metric-icon amber"><AlertTriangle size={17}/></div><span>Classes found</span><strong>{classCounts.length || '—'}</strong><small>{classCounts.slice(0, 3).map(([name]) => name).join(', ') || 'No detections yet'}</small></div><div className="metric-card"><div className="metric-icon"><Clock3 size={17}/></div><span>Video duration</span><strong>{file && videoRef.current?.duration && Number.isFinite(videoRef.current.duration) ? `${Math.floor(videoRef.current.duration/60)}:${String(Math.floor(videoRef.current.duration%60)).padStart(2,'0')}` : '—'}</strong><small>{file?'Duration loads with preview':'No video selected'}</small></div></div>

        <div className="bottom-grid"><section className="panel timeline-panel"><div className="panel-heading"><div><div className="section-kicker">04 / ACTIVITY</div><h2>Event timeline</h2></div><span className="muted-label">VIDEO EVENTS</span></div>{analysis?.detections?.length ? <div className="detection-list">{analysis.detections.slice(0, 14).map((item, index) => <div className="detection-row" key={item.frame_number + '-' + index}><div><strong>{item.class_name}</strong><small>Frame {item.frame_number} · {item.timestamp_seconds.toFixed(1)}s</small></div><span>{Math.round(item.confidence * 100)}%</span></div>)}{analysis.detections_truncated && <small className="detection-footnote">Showing the first {analysis.detections.length} detections. The API stores {analysis.detection_count} in total.</small>}</div> : <div className="empty-state"><div className="empty-icon"><Activity size={22}/></div><strong>{analysis?.status === 'completed' ? 'No objects detected' : 'No detections yet'}</strong><span>{analysis?.status === 'completed' ? 'No objects passed the current confidence threshold in the sampled frames.' : 'Detected objects and their timestamps will appear here after a video is analysed.'}</span></div>}</section><section className="panel report-panel"><div className="panel-heading"><div><div className="section-kicker">05 / REPORT</div><h2>Security assessment</h2></div><Shield size={18} className="report-shield"/></div><div className="report-empty">{analysis?.preview_url ? <img className="detection-preview" src={analysis.preview_url} alt="Annotated object-detection frame"/> : <div className="report-orbit"><ShieldAlert size={25}/></div>}<strong>{analysis?.preview_url ? 'Annotated detection frame' : 'No annotated frame yet'}</strong><p>{analysis?.summary?.model ? analysis.summary.model + ' · ' + analysis.summary.frames_analyzed + ' sampled frames' : 'The first frame containing detections will appear here after analysis.'}</p>{classCounts.slice(0, 6).map(([name, count]) => <span className="class-count" key={name}>{name}: {count}</span>)}<span>DETECTION ONLY · HUMAN REVIEW REQUIRED</span></div></section></div>
        <footer><span>VISION <b>·</b> BY BLACK SPACE</span><span>VIDEO INTELLIGENCE WORKSPACE <b>·</b> OBJECT DETECTION 0.2.0</span></footer>
      </div>
    </main>
  </div>
}