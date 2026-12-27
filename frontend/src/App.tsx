import { useEffect, useRef, useState } from 'react'
import { Activity, AlertTriangle, ArrowUpRight, Bell, CheckCircle2, ChevronDown, Clock3, Expand, FileVideo, Fingerprint, LayoutDashboard, Menu, Moon, Palette, Play, Scan, Shield, ShieldAlert, Sun, UploadCloud, Video, Waves, X } from 'lucide-react'

type Phase = 'idle' | 'ready' | 'processing' | 'complete'
type Theme = 'light' | 'dark' | 'lavender' | 'ocean'

type DetectionItem = { frame_number: number; timestamp_seconds: number; tracking_id?: number | null; class_tracking_id?: number | null; class_id: number; class_name: string; confidence: number; x1: number; y1: number; x2: number; y2: number }
type IdentityPathPoint = { frame_number: number; timestamp_seconds: number; x: number; y: number; box_width: number; box_height: number }
type ObjectSearchResult = { tracking_id: number; object_id: string; class_name: string; class_tracking_id: number; identity_status: 'verified' | 'provisional'; similarity_score: number; best_timestamp_seconds: number; best_frame_number: number; sample_count: number; thumbnail_url?: string | null }
type ObjectIdentity = { tracking_id: number; object_id: string; tracklet_count: number; tracklet_ids: number[]; identity_confidence: number; identity_method: string; identity_status?: 'verified' | 'provisional'; class_id: number; class_name: string; class_tracking_id: number; first_seen_seconds: number; last_seen_seconds: number; first_seen_frame: number; last_seen_frame: number; observation_count: number; average_confidence: number; dominant_color: string; color_consistency: number; shape_description: string; aspect_ratio: number; relative_size_percent: number; relative_size_label: string; visual_summary: string; vehicle_make?: string | null; vehicle_model?: string | null; vehicle_make_confidence?: number; vehicle_model_confidence?: number; vehicle_make_consistency?: number; vehicle_model_consistency?: number; vehicle_recognition_model?: string | null; sample_frame_number: number; thumbnail_url?: string | null; path: IdentityPathPoint[]; identification_scope: string; limitations: string[] }
const formatTimestamp = (seconds: number) => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0')
type AnalysisJob = {
  id: string; video_id: string; status: string; message: string; progress: number;
  processed_frames: number; total_frames: number; detection_count: number;
  duration_seconds?: number | null; model_name?: string | null; error?: string | null;
  preview_url?: string | null; annotated_video_url?: string | null; annotated_video_download_url?: string | null; detections_truncated?: boolean;
  summary?: { frames_analyzed: number; total_detections: number; objects_by_class: Record<string, number>; tracked_entities?: number; tracking_model?: string; annotated_video_frames?: number; annotated_tracks?: number; annotation_confidence_threshold?: number; annotation_visible_confidence_threshold?: number; annotation_min_observations?: number; annotated_video_warning?: string | null; annotated_video_note?: string | null; raw_tracker_ids?: number; merged_track_fragments?: number; identity_engine?: string; identity_registry?: { mode?: string; profiles_created?: number; tracklets_compared?: number; matched_tracklets?: number; provisional_profiles?: number }; vehicle_recognition?: { name?: string; status?: string; load_attempted?: boolean; download_checksum_verified?: boolean; model_loaded?: boolean; inference_success_rate?: number; inferences?: number; inference_failures?: number; last_inference_error?: string | null; error?: string | null; sampled_vehicle_crops?: number; plate_ocr_enabled?: boolean; note?: string }; camera_motion_compensation?: { accepted_transforms?: number; last_inlier_ratio?: number }; reidentification_models?: { loaded_models?: string[]; unavailable_models?: Record<string, string> }; model: string; sampling_interval_seconds: number; warning?: string | null } | null;
  detections: DetectionItem[]; object_profiles?: ObjectIdentity[]
}
const API_BASE = ''
const formatSize = (bytes: number) => bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`

export default function App() {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const saved = window.localStorage.getItem('vision_theme')
      return saved === 'dark' || saved === 'lavender' || saved === 'ocean' || saved === 'light' ? saved : 'light'
    } catch {
      return 'light'
    }
  })
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [phase, setPhase] = useState<Phase>('idle')
  const [progress, setProgress] = useState(0)
  const [apiMessage, setApiMessage] = useState('')
  const [apiError, setApiError] = useState('')
  const [analysis, setAnalysis] = useState<AnalysisJob | null>(null)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [previewOpen, setPreviewOpen] = useState(false)
  const [selectedIdentityTrackingId, setSelectedIdentityTrackingId] = useState<number | null>(null)
  const [profilesExpanded, setProfilesExpanded] = useState(false)
  const [referenceImage, setReferenceImage] = useState<File | null>(null)
  const [objectType, setObjectType] = useState<'person' | 'vehicle'>('person')
  const [objectSearchLoading, setObjectSearchLoading] = useState(false)
  const [objectSearchError, setObjectSearchError] = useState('')
  const [objectSearchResults, setObjectSearchResults] = useState<ObjectSearchResult[]>([])
  const inputRef = useRef<HTMLInputElement>(null)
  const referenceImageInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const annotatedVideoRef = useRef<HTMLVideoElement>(null)
  const activeJobIdRef = useRef<string | null>(null)
  const pollRunRef = useRef(0)
  const pollAbortRef = useRef<AbortController | null>(null)
  const uploadAbortRef = useRef<AbortController | null>(null)
  const classCounts = Object.entries(analysis?.summary?.objects_by_class || {}).sort((a, b) => b[1] - a[1])
  const identityProfiles = analysis?.object_profiles || []
  const selectedIdentity = identityProfiles.find(item => item.tracking_id === selectedIdentityTrackingId) || identityProfiles[0]

  useEffect(() => {
    document.documentElement.dataset.visionTheme = theme
    try { window.localStorage.setItem('vision_theme', theme) } catch { /* Theme remains active for this session. */ }
  }, [theme])

  useEffect(() => {
    const savedJobId = window.localStorage.getItem('vision_active_job_id')
    if (savedJobId) {
      activeJobIdRef.current = savedJobId
      setActiveJobId(savedJobId)
      setPhase('ready')
      setApiMessage('A previously started analysis job is saved. Resume its status when ready.')
    }
    return () => {
      pollRunRef.current += 1
      pollAbortRef.current?.abort()
      uploadAbortRef.current?.abort()
      if (preview) URL.revokeObjectURL(preview)
    }
  }, [preview])

  useEffect(() => {
    if (!previewOpen) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setPreviewOpen(false)
    }
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [previewOpen])

  const clearActiveJob = () => {
    activeJobIdRef.current = null
    setActiveJobId(null)
    window.localStorage.removeItem('vision_active_job_id')
  }
  const stopPolling = () => {
    pollRunRef.current += 1
    pollAbortRef.current?.abort()
    pollAbortRef.current = null
    uploadAbortRef.current?.abort()
    uploadAbortRef.current = null
  }
  const chooseReferenceImage = (picked?: File) => {
    if (!picked) return
    if (!picked.type.startsWith('image/')) { alert('Please choose a JPG, PNG or WEBP image.'); return }
    if (picked.size > 15 * 1024 * 1024) { alert('The reference image must be 15 MB or smaller.'); return }
    setReferenceImage(picked)
    setObjectSearchResults([])
    setObjectSearchError('')
  }

  const searchForObject = async () => {
    if (!analysis || !referenceImage || !['completed', 'partial'].includes(analysis.status) || objectSearchLoading) return
    setObjectSearchLoading(true)
    setObjectSearchError('')
    setObjectSearchResults([])
    try {
      const body = new FormData()
      body.append('target_image', referenceImage)
      body.append('object_type', objectType)
      const response = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(analysis.id) + '/object-search', {
        method: 'POST',
        body
      })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'Vision could not search for that object in this video.')
      const matches = Array.isArray(payload.results) ? payload.results as ObjectSearchResult[] : []
      setObjectSearchResults(matches)
      if (matches.length) {
        setSelectedIdentityTrackingId(matches[0].tracking_id)
        setProfilesExpanded(true)
      }
      if (!matches.length) setObjectSearchError('No appearance candidates could be generated for this object type in the analysed video.')
    } catch (error) {
      setObjectSearchError(error instanceof Error ? error.message : 'Object search failed.')
    } finally {
      setObjectSearchLoading(false)
    }
  }

  const chooseFile = (picked?: File) => {
    if (!picked) return
    if (!picked.type.startsWith('video/')) { alert('Please choose a video file.'); return }
    if (picked.size > 500 * 1024 * 1024) { alert('Maximum file size is 500 MB.'); return }
    stopPolling()
    clearActiveJob()
    if (preview) URL.revokeObjectURL(preview)
    setFile(picked); setPreview(URL.createObjectURL(picked)); setPhase('ready'); setProgress(0); setApiError(''); setApiMessage(''); setAnalysis(null); setSelectedIdentityTrackingId(null); setProfilesExpanded(false); setObjectSearchResults([]); setObjectSearchError('')
  }
  const pollAnalysis = async (jobId: string, runId: number) => {
    let consecutiveErrors = 0
    while (runId === pollRunRef.current) {
      const controller = new AbortController()
      pollAbortRef.current = controller
      try {
        const response = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(jobId), { signal: controller.signal })
        if (!response.ok) {
          if (response.status === 429 || response.status >= 500) {
            throw new Error('The analysis service is temporarily unavailable (' + response.status + ').')
          }
          const detail = await response.json().catch(() => ({}))
          const permanentError = new Error(detail.detail || 'Could not retrieve this analysis job (' + response.status + ').') as Error & { permanent?: boolean }
          permanentError.permanent = true
          throw permanentError
        }

        const updated = await response.json() as AnalysisJob
        setAnalysis(updated)
        setProgress(current => Math.max(current, Math.min(99, 50 + Math.round((updated.progress || 0) / 2))))
        setApiMessage(updated.message || 'Analysis status updated.')
        consecutiveErrors = 0

        if (updated.status === 'completed' || updated.status === 'partial') {
          setProgress(100)
          setPhase('complete')
          setApiError('')
          clearActiveJob()
          return
        }
        if (updated.status === 'failed') {
          setPhase('ready')
          setApiError(updated.error || updated.message || 'Object detection failed.')
          clearActiveJob()
          return
        }
      } catch (error) {
        if (controller.signal.aborted || runId !== pollRunRef.current) return
        const failure = error as Error & { permanent?: boolean }
        if (failure.permanent) {
          setPhase('ready')
          setApiError(failure.message)
          clearActiveJob()
          return
        }
        consecutiveErrors += 1
        if (consecutiveErrors >= 8) {
          setPhase('ready')
          setApiError('Connection interrupted. Your analysis job is still saved on Railway. Click Resume analysis status to reconnect without uploading the video again.')
          setApiMessage('The server-side analysis continues independently.')
          return
        }
        setApiMessage('Connection interrupted. Retrying status check (' + consecutiveErrors + '/8)...')
      } finally {
        if (pollAbortRef.current === controller) pollAbortRef.current = null
      }
      const delay = consecutiveErrors ? Math.min(1000 * Math.pow(2, consecutiveErrors - 1), 10000) : 1200
      await new Promise(resolve => window.setTimeout(resolve, delay))
    }
  }

  const analyze = async () => {
    if (phase === 'processing') return
    if (activeJobIdRef.current) {
      setApiError('')
      setPhase('processing')
      const runId = ++pollRunRef.current
      await pollAnalysis(activeJobIdRef.current, runId)
      return
    }
    if (!file) return

    stopPolling()
    const uploadController = new AbortController()
    uploadAbortRef.current = uploadController
    setPhase('processing')
    setProgress(0)
    setApiError('')
    setApiMessage('Preparing a resumable video upload...')
    setAnalysis(null)
    let uploadId: string | null = null

    try {
      const initResponse = await fetch(API_BASE + '/api/v1/videos/uploads', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: file.name,
          content_type: file.type || 'application/octet-stream',
          size_bytes: file.size
        }),
        signal: uploadController.signal
      })
      if (!initResponse.ok) {
        const detail = await initResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not start video upload (' + initResponse.status + ').')
      }
      const uploadSession = await initResponse.json() as { upload_id: string; chunk_size: number; expected_chunks: number }
      uploadId = uploadSession.upload_id

      for (let index = 0; index < uploadSession.expected_chunks; index += 1) {
        const start = index * uploadSession.chunk_size
        const end = Math.min(file.size, start + uploadSession.chunk_size)
        const chunk = file.slice(start, end)
        let completed = false
        let lastError = 'Video chunk upload failed.'

        for (let attempt = 0; attempt < 4 && !completed; attempt += 1) {
          try {
            const chunkResponse = await fetch(
              API_BASE + '/api/v1/videos/uploads/' + uploadSession.upload_id + '/chunks/' + index,
              { method: 'PUT', headers: { 'Content-Type': 'application/octet-stream' }, body: chunk, signal: uploadController.signal }
            )
            if (chunkResponse.ok) {
              completed = true
            } else {
              const detail = await chunkResponse.json().catch(() => ({}))
              lastError = detail.detail || 'Video chunk upload failed (' + chunkResponse.status + ').'
              if (chunkResponse.status < 500 && chunkResponse.status !== 429) throw new Error(lastError)
            }
          } catch (error) {
            lastError = error instanceof Error ? error.message : 'Network error during chunk upload.'
            if (attempt === 3) throw new Error(lastError)
          }
          if (!completed) await new Promise(resolve => window.setTimeout(resolve, 600 * (attempt + 1)))
        }

        if (!completed) throw new Error(lastError)
        const percent = Math.round(end / file.size * 100)
        setProgress(current => Math.max(current, Math.round(percent * 0.45)))
        setApiMessage('Uploading video: ' + percent + '%')
      }

      setApiMessage('Assembling uploaded video on Railway...')
      const completeResponse = await fetch(API_BASE + '/api/v1/videos/uploads/' + uploadSession.upload_id + '/complete', { method: 'POST', signal: uploadController.signal })
      if (!completeResponse.ok) {
        const detail = await completeResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not assemble uploaded video (' + completeResponse.status + ').')
      }
      const uploaded = await completeResponse.json() as { id: string; filename: string }
      uploadId = null
      setProgress(current => Math.max(current, 50))
      setApiMessage('Video received. Creating the object-detection job...')

      const analysisResponse = await fetch(API_BASE + '/api/v1/videos/' + encodeURIComponent(uploaded.id) + '/analysis', { method: 'POST', signal: uploadController.signal })
      if (!analysisResponse.ok) {
        const detail = await analysisResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not create analysis job (' + analysisResponse.status + ').')
      }
      const created = await analysisResponse.json() as AnalysisJob
      activeJobIdRef.current = created.id
      setActiveJobId(created.id)
      window.localStorage.setItem('vision_active_job_id', created.id)
      setAnalysis(created)
      const runId = ++pollRunRef.current
      await pollAnalysis(created.id, runId)
    } catch (error) {
      if (uploadId) {
        fetch(API_BASE + '/api/v1/videos/uploads/' + uploadId, { method: 'DELETE' }).catch(() => undefined)
      }
      if (!uploadController.signal.aborted) {
        setApiError(error instanceof Error ? error.message : 'Could not complete the video analysis request.')
        setPhase('ready')
      }
    } finally {
      if (uploadAbortRef.current === uploadController) uploadAbortRef.current = null
    }
  }

  const reset = () => { stopPolling(); clearActiveJob(); if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(''); setPhase('idle'); setProgress(0); setApiMessage(''); setApiError(''); setAnalysis(null); setSelectedIdentityTrackingId(null); setProfilesExpanded(false); setReferenceImage(null); setObjectSearchResults([]); setObjectSearchError(''); if (referenceImageInputRef.current) referenceImageInputRef.current.value = ''; if (inputRef.current) inputRef.current.value = '' }

  return <div className="app-shell" data-theme={theme}>
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Scan size={21}/></div><div><strong>VISION</strong><span>BY BLACK SPACE</span></div></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav><a className="nav-item active"><LayoutDashboard size={17}/> Overview</a><a className="nav-item muted"><Video size={17}/> Video analysis <span className="soon">LIVE</span></a><a className="nav-item muted"><Shield size={17}/> Intelligence reports</a></nav>
      <div className="sidebar-bottom"><div className="system-card"><div className="system-top"><span className="pulse-dot"/> SYSTEM STATUS</div><strong>YOLOX-Nano detection</strong><small>CPU inference · Railway worker</small></div><div className="profile"><div className="avatar">BS</div><div><strong>Black Space</strong><small>Vision workspace</small></div><ChevronDown size={15}/></div></div>
    </aside>

    <main className="main">
      <header className="topbar">
        <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>Video intelligence</strong></div>
        <div className="top-actions">
          <span className="environment"><i/> LIVE API</span>
          <div className="theme-switcher" aria-label="Choose appearance">
            <span className="theme-label">APPEARANCE</span>
            <button type="button" className={theme === 'light' ? 'theme-option active' : 'theme-option'} onClick={() => setTheme('light')} aria-label="Light theme" aria-pressed={theme === 'light'} title="Light"><Sun size={15}/></button>
            <button type="button" className={theme === 'dark' ? 'theme-option active' : 'theme-option'} onClick={() => setTheme('dark')} aria-label="Dark theme" aria-pressed={theme === 'dark'} title="Dark"><Moon size={15}/></button>
            <button type="button" className={theme === 'lavender' ? 'theme-option active' : 'theme-option'} onClick={() => setTheme('lavender')} aria-label="Light purple theme" aria-pressed={theme === 'lavender'} title="Lavender"><Palette size={15}/></button>
            <button type="button" className={theme === 'ocean' ? 'theme-option active' : 'theme-option'} onClick={() => setTheme('ocean')} aria-label="Light blue theme" aria-pressed={theme === 'ocean'} title="Ocean blue"><Waves size={15}/></button>
          </div>
          <button className="icon-button" aria-label="Notifications"><Bell size={18}/><em/></button><div className="top-avatar">BS</div><button className="mobile-menu" aria-label="Menu"><Menu/></button>
        </div>
      </header>
      <div className="content">
        <section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> VIDEO INTELLIGENCE</div><h1>Video intelligence</h1><p>Upload footage, understand what happened, and find the objects that matter.</p></div><div className="heading-meta"><span className="live-indicator"/> PRIVATE WORKSPACE <span className="meta-divider"/> V 0.3.0</div></section>

        <div className="notice"><div className="notice-icon"><Activity size={17}/></div><div><strong>Object detection enabled</strong><span>Vision now analyses sampled video frames with YOLOX-Nano. Results include object classes, confidence scores, bounding boxes and persistent track IDs across sampled frames. Threat assessment remains a separate future capability.</span></div><button aria-label="Dismiss notice"><X size={16}/></button></div>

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
            <div className="panel-heading"><div><div className="section-kicker">02 / PROCESSING</div><h2>Object detection</h2></div><div className="status-tag"><span className={phase==='complete'?'green-dot':''}/>{analysis?.status === 'failed' ? 'FAILED' : analysis?.status === 'partial' ? 'PARTIAL' : phase==='processing'?'PROCESSING':phase==='complete'?'COMPLETE':phase==='ready'?'READY':'STANDBY'}</div></div>
            <div className="analysis-intro"><div className="scan-illustration"><Scan size={35}/><span/></div><div><strong>YOLOX-Nano + ByteTrack analysis</strong><p>Detects objects and tracks their movement across sampled frames using Kalman motion prediction and two-stage confidence matching.</p></div></div>
            <div className="capability-list"><div><span className="cap-icon"><Fingerprint size={16}/></span><span>Object identification</span><small>YOLOX-NANO ACTIVE</small></div><div><span className="cap-icon"><Activity size={16}/></span><span>Movement tracking</span><small>BYTETRACK ACTIVE</small></div><div><span className="cap-icon"><ShieldAlert size={16}/></span><span>Threat assessment</span><small>NEXT STAGE</small></div></div>
            {phase==='processing' || phase==='complete' ? <div className="progress-wrap"><div className="progress-copy"><span>{phase==='complete'?'Object detection complete':(apiMessage || analysis?.message || 'Uploading video and starting detection...')}</span><strong>{progress}%</strong></div><div className="progress-track"><i style={{width:`${progress}%`}}/></div><small>{analysis?.processed_frames || 0} of {analysis?.total_frames || 0} sampled frames analysed · {analysis?.model_name || 'Preparing YOLOX-Nano CPU model'}</small></div> : <div className="ready-hint"><Clock3 size={15}/><span>{activeJobId?'A saved job is available. Resume its status without uploading again.':file?'Video is ready. Start object detection when you are ready.':'Upload a video to start object detection.'}</span></div>}
            <button className="analyze-button" disabled={(!file && !activeJobId) || phase==='processing'} onClick={analyze}><Play size={16} fill="currentColor"/>{phase==='complete'?'Run detection again':'Start object detection'}<ArrowUpRight size={16}/></button>
            {apiError && <div className="completion-note error-note"><AlertTriangle size={16}/> {apiError}</div>}{phase==='complete' && <div className="completion-note"><CheckCircle2 size={16}/> {apiMessage || 'Video uploaded and analysis job created.'}</div>}
          </section>
        </div>

        <div className="results-heading"><div><div className="section-kicker">03 / INTELLIGENCE OUTPUT</div><h2>Analysis overview</h2></div><span className="sample-label">{analysis?.status === 'completed' ? 'DETECTION RESULTS' : analysis?.status === 'partial' ? 'PARTIAL RESULTS' : analysis?.status === 'failed' ? 'ANALYSIS FAILED' : analysis?.status === 'processing' ? 'DETECTION RUNNING' : analysis?.status === 'queued' ? 'QUEUED' : activeJobId ? 'JOB SAVED' : 'AWAITING VIDEO'}</span></div>
        <div className="metric-grid"><div className="metric-card"><div className="metric-icon"><Scan size={17}/></div><span>Object detections</span><strong>{analysis?.detection_count ?? '—'}</strong><small>{analysis?.processed_frames ? 'Across ' + analysis.processed_frames + ' sampled frames' : 'No analysis run yet'}</small></div><div className="metric-card"><div className="metric-icon"><Activity size={17}/></div><span>Tracked entities</span><strong>{analysis?.summary?.tracked_entities ?? '—'}</strong><small>{analysis?.summary?.tracked_entities != null ? 'Confirmed video-local object identities' : 'No tracking results yet'}</small></div><div className="metric-card"><div className="metric-icon amber"><AlertTriangle size={17}/></div><span>Classes found</span><strong>{classCounts.length || '—'}</strong><small>{classCounts.slice(0, 3).map(([name]) => name).join(', ') || 'No detections yet'}</small></div><div className="metric-card"><div className="metric-icon"><Clock3 size={17}/></div><span>Video duration</span><strong>{file && videoRef.current?.duration && Number.isFinite(videoRef.current.duration) ? `${Math.floor(videoRef.current.duration/60)}:${String(Math.floor(videoRef.current.duration%60)).padStart(2,'0')}` : '—'}</strong><small>{file?'Duration loads with preview':'No video selected'}</small></div></div>

        {analysis?.summary?.vehicle_recognition && <section className="panel" style={{marginBottom:18,padding:18}}>
          <div className="panel-heading"><div><div className="section-kicker">VEHICLE SPECIALIST MODEL</div><h2>VehicleDINO diagnostics</h2></div><span className={analysis.summary.vehicle_recognition.status === 'loaded' && (analysis.summary.vehicle_recognition.inferences ?? 0) > 0 ? 'status-tag success' : analysis.summary.vehicle_recognition.status === 'unavailable' || (analysis.summary.vehicle_recognition.inference_failures ?? 0) > 0 ? 'status-tag error' : 'status-tag'}>{analysis.summary.vehicle_recognition.status === 'loaded' && (analysis.summary.vehicle_recognition.inferences ?? 0) > 0 ? 'MODEL ACTIVE' : analysis.summary.vehicle_recognition.status === 'loaded' ? 'LOADED · NO INFERENCES' : analysis.summary.vehicle_recognition.status === 'unavailable' ? 'MODEL UNAVAILABLE' : 'NOT ATTEMPTED'}</span></div>
          <p>{analysis.summary.vehicle_recognition.note || 'Specialist vehicle profiling status from this analysis.'}</p>
          <div className="capability-list"><div><span>Model load attempted</span><strong>{analysis.summary.vehicle_recognition.load_attempted ? 'YES' : 'NO'}</strong></div><div><span>SHA-256 verified</span><strong>{analysis.summary.vehicle_recognition.download_checksum_verified ? 'YES' : 'NO'}</strong></div><div><span>Vehicle crops sampled</span><strong>{analysis.summary.vehicle_recognition.sampled_vehicle_crops ?? 0}</strong></div><div><span>Model inferences</span><strong>{analysis.summary.vehicle_recognition.inferences ?? 0}</strong></div><div><span>Crop inference failures</span><strong>{analysis.summary.vehicle_recognition.inference_failures ?? 0}</strong></div><div><span>Inference success rate</span><strong>{Math.round((analysis.summary.vehicle_recognition.inference_success_rate ?? 0) * 100)}%</strong></div><div><span>Plate OCR</span><strong>{analysis.summary.vehicle_recognition.plate_ocr_enabled ? 'ENABLED' : 'DISABLED'}</strong></div></div>
          {analysis.summary.vehicle_recognition.error && <div className="completion-note error-note"><AlertTriangle size={16}/> VehicleDINO load/download error: {analysis.summary.vehicle_recognition.error}</div>}
          {analysis.summary.vehicle_recognition.last_inference_error && <div className="completion-note error-note"><AlertTriangle size={16}/> Last crop inference error: {analysis.summary.vehicle_recognition.last_inference_error}</div>}
          {analysis.summary.vehicle_recognition.status === 'unavailable' && <div className="completion-note error-note"><AlertTriangle size={16}/> Specialist model unavailable. Existing tracking and appearance recognition were used as fallback; this result was not produced by VehicleDINO.</div>}
        </section>}
        {(analysis?.status === 'completed' || analysis?.status === 'partial') && <section className="panel object-search-panel">
          <div className="panel-heading"><div><div className="section-kicker">03 / VISUAL SEARCH</div><h2>Find an object in this video</h2></div><span className="sample-label">SEARCH CURRENT VIDEO</span></div>
          <p className="object-search-intro">Upload a clear reference image of a person or road vehicle. Vision will compare its appearance against the confirmed object tracks in this analysed video and rank the closest profile candidates.</p>
          <div className="object-search-controls">
            <input ref={referenceImageInputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={event => chooseReferenceImage(event.target.files?.[0])}/>
            <button type="button" className="reference-image-picker" onClick={() => referenceImageInputRef.current?.click()}><UploadCloud size={18}/><span><strong>{referenceImage ? referenceImage.name : 'Upload reference image'}</strong><small>{referenceImage ? formatSize(referenceImage.size) + ' · Ready to search' : 'JPG, PNG or WEBP · max 15 MB'}</small></span><ArrowUpRight size={15}/></button>
            <label className="object-type-select"><span>OBJECT TYPE</span><select value={objectType} onChange={event => { setObjectType(event.target.value as 'person' | 'vehicle'); setObjectSearchResults([]); setObjectSearchError('') }}><option value="person">Person</option><option value="vehicle">Vehicle (car, bus or truck)</option></select></label>
            <button type="button" className="analyze-button object-search-button" disabled={!referenceImage || objectSearchLoading} onClick={searchForObject}><Scan size={16}/>{objectSearchLoading ? 'Searching appearances...' : 'Search for this object'}<ArrowUpRight size={16}/></button>
          </div>
          <div className="object-search-note">Use a tightly cropped, reasonably clear image. This first version searches people and cars, buses or trucks using OSNet appearance embeddings; motorcycles, bicycles and other classes are not covered by this matcher. Similarity ranks candidates and is not proof of identity.</div>
          {objectSearchLoading && <div className="ready-hint"><Clock3 size={15}/> Comparing reference appearance against the video’s tracked object samples...</div>}
          {objectSearchError && <div className="completion-note error-note"><AlertTriangle size={16}/>{objectSearchError}</div>}
          {objectSearchResults.length > 0 && <div className="object-search-results"><div className="object-search-results-heading"><strong>{objectSearchResults.length} closest profile candidates</strong><span>Review the image and timestamp for each result.</span></div>
            {objectSearchResults.map(match => {
              const matchedProfile = identityProfiles.find(profile => profile.tracking_id === match.tracking_id)
              return <button type="button" className="object-search-result" key={match.tracking_id} onClick={() => { setSelectedIdentityTrackingId(match.tracking_id); setProfilesExpanded(true) }}>
                {matchedProfile?.thumbnail_url ? <img src={matchedProfile.thumbnail_url} alt={match.object_id + ' best observed appearance'}/> : <div className="identity-placeholder"><Fingerprint size={20}/><span>NO CROP</span></div>}
                <span className="object-search-result-copy"><strong>{match.object_id} · {match.class_name.toUpperCase()} #{match.class_tracking_id}</strong><small>{match.identity_status.toUpperCase()} · best appearance at {formatTimestamp(match.best_timestamp_seconds)}</small><small>Similarity {Math.round(match.similarity_score * 100)}% · {match.sample_count} crops compared</small></span>
                <ArrowUpRight size={15}/>
              </button>
            })}
          </div>}
        </section>}

        {(analysis?.status === 'completed' || analysis?.status === 'partial') && <section className="panel identity-panel">
          <div className="panel-heading"><div><div className="section-kicker">04 / OBJECT REGISTER</div><h2>Object register</h2></div><div className="identity-actions"><span className="identity-count">{identityProfiles.filter(profile => profile.identity_status === 'verified').length} VERIFIED · {identityProfiles.filter(profile => profile.identity_status === 'provisional').length} PROVISIONAL</span><button type="button" className="all-profiles-button" onClick={() => setProfilesExpanded(value => !value)} aria-expanded={profilesExpanded}><Fingerprint size={14}/>{profilesExpanded ? 'Hide profiles' : 'Open all profiles'}<ChevronDown size={14} className={profilesExpanded ? 'rotated' : ''}/></button></div></div>
          {identityProfiles.length ? <>
            {profilesExpanded && <>
            <div className="identity-grid">{identityProfiles.map(profile => <button type="button" key={profile.tracking_id} className={selectedIdentity?.tracking_id === profile.tracking_id ? 'identity-card selected' : 'identity-card'} onClick={() => setSelectedIdentityTrackingId(profile.tracking_id)}>
              {profile.thumbnail_url ? <img src={profile.thumbnail_url} alt={profile.class_name + ' ' + profile.class_tracking_id + ' best observed frame'}/> : <div className="identity-placeholder"><Fingerprint size={25}/><span>NO CLEAR CROP</span></div>}
              <div className="identity-card-copy"><strong>{profile.class_name.toUpperCase()} #{profile.class_tracking_id}</strong><span>{profile.dominant_color === 'unclear' ? 'Color not clear' : profile.dominant_color + ' appearance'} · {profile.relative_size_label}</span><small>{profile.object_id || ('OBJ-' + String(profile.tracking_id).padStart(4, '0'))} · {profile.tracklet_count || 1} tracking segment{(profile.tracklet_count || 1) === 1 ? '' : 's'}</small><small className={profile.identity_status === 'provisional' ? 'identity-status provisional' : 'identity-status'}>{profile.identity_status === 'provisional' ? 'PROVISIONAL · needs more evidence' : 'VERIFIED IDENTITY'}</small><small>First seen {formatTimestamp(profile.first_seen_seconds)} · {profile.observation_count} observations</small></div>
              <ArrowUpRight size={15} className="identity-open-icon"/>
            </button>)}</div>
            {selectedIdentity && <div className="identity-detail">
              <div className="identity-detail-heading"><div><div className="section-kicker">SELECTED OBJECT PROFILE</div><h3>{selectedIdentity.object_id || ('OBJ-' + String(selectedIdentity.tracking_id).padStart(4, '0'))} · {selectedIdentity.class_name.toUpperCase()} #{selectedIdentity.class_tracking_id}</h3><p>{selectedIdentity.visual_summary}</p><small className={selectedIdentity.identity_status === 'provisional' ? 'identity-status provisional' : 'identity-status'}>{selectedIdentity.identity_status === 'provisional' ? 'PROVISIONAL · similar profile needs more evidence' : 'VERIFIED IDENTITY'}</small></div><span className="identity-scope">{selectedIdentity.identification_scope}</span></div>
              <div className="identity-detail-grid">
                <div className="identity-facts">
                  {(selectedIdentity.vehicle_make || selectedIdentity.vehicle_model) && <div className="identity-fact"><span>Vehicle make / model · VehicleDINO</span><strong>{[selectedIdentity.vehicle_make, selectedIdentity.vehicle_model].filter(Boolean).join(' ')}</strong><small>Confidence {Math.round((selectedIdentity.vehicle_make_confidence || 0) * 100)}% / {Math.round((selectedIdentity.vehicle_model_confidence || 0) * 100)}% · agreement {Math.round((selectedIdentity.vehicle_make_consistency || 0) * 100)}% / {Math.round((selectedIdentity.vehicle_model_consistency || 0) * 100)}%</small></div>}<div className="identity-fact"><span>Dominant visible color</span><strong>{selectedIdentity.dominant_color}</strong><small>{Math.round(selectedIdentity.color_consistency * 100)}% color-sample consistency</small></div>
                  <div className="identity-fact"><span>Bounding-box shape</span><strong>{selectedIdentity.shape_description}</strong><small>{selectedIdentity.aspect_ratio.toFixed(2)}:1 width-to-height ratio</small></div>
                  <div className="identity-fact"><span>Relative size in frame</span><strong>{selectedIdentity.relative_size_percent.toFixed(2)}%</strong><small>{selectedIdentity.relative_size_label}; not a physical measurement</small></div>
                  <div className="identity-fact"><span>Detection confidence</span><strong>{Math.round(selectedIdentity.average_confidence * 100)}%</strong><small>Average across confirmed observations</small></div>
                  <div className="identity-fact"><span>Tracking segments combined</span><strong>{selectedIdentity.tracklet_count || 1}</strong><small>Temporary tracker IDs belonging to this object</small></div>
                  <div className="identity-fact"><span>Identity match score</span><strong>{selectedIdentity.identity_confidence === 1 && selectedIdentity.tracklet_count === 1 ? 'Single track' : Math.round(selectedIdentity.identity_confidence * 100) + '%'}</strong><small>{selectedIdentity.identity_method || 'Legacy tracking identity'}</small></div>
                  <div className="identity-fact"><span>First seen</span><strong>{formatTimestamp(selectedIdentity.first_seen_seconds)}</strong><small>Frame {selectedIdentity.first_seen_frame}</small></div>
                  <div className="identity-fact"><span>Last seen</span><strong>{formatTimestamp(selectedIdentity.last_seen_seconds)}</strong><small>Frame {selectedIdentity.last_seen_frame}</small></div>
                </div>
                <div className="identity-route"><div className="section-kicker">MOVEMENT THROUGH CAMERA VIEW</div><svg viewBox="0 0 100 100" role="img" aria-label="Object centre-position trail within the video frame"><rect x="1" y="1" width="98" height="98" rx="5"/><polyline points={selectedIdentity.path.map(point => (point.x * 100) + ',' + (point.y * 100)).join(' ')}/>{selectedIdentity.path.length > 0 && <><circle cx={selectedIdentity.path[0].x * 100} cy={selectedIdentity.path[0].y * 100} r="2.7" className="route-start"/><circle cx={selectedIdentity.path[selectedIdentity.path.length - 1].x * 100} cy={selectedIdentity.path[selectedIdentity.path.length - 1].y * 100} r="2.7" className="route-end"/></>}</svg><div className="route-legend"><span>START</span><span>{selectedIdentity.path.length} sampled positions</span><span>LAST</span></div><p>Path shows the object's centre within this camera frame. It is not a real-world geographic location.</p></div>
              </div>
              <div className="identity-caveat"><strong>Identification limits</strong><span>{selectedIdentity.limitations.join(' ')}</span></div>
            </div>}
            </>}
          </> : <div className="identity-empty"><Fingerprint size={22}/><strong>No confirmed object identities</strong><span>Vision creates profiles for tracks that pass the existing confirmation checks. One-frame detections are excluded to avoid creating unreliable identities.</span></div>}
        </section>}

        <div className="bottom-grid"><section className="panel timeline-panel"><div className="panel-heading"><div><div className="section-kicker">06 / EVENT ACTIVITY</div><h2>Event timeline</h2></div><span className="muted-label">CONFIRMED TRACKS</span></div>{analysis?.detections?.length ? <div className="detection-list">{analysis.detections.slice(0, 14).map((item, index) => <div className="detection-row" key={item.frame_number + '-' + index}><div><strong>{item.class_name.toUpperCase()} #{item.class_tracking_id ?? item.tracking_id ?? '—'}</strong><small>Frame {item.frame_number} · {item.timestamp_seconds.toFixed(1)}s</small></div><span>{Math.round(item.confidence * 100)}%</span></div>)}{analysis.detections.length > 14 && <small className="detection-footnote">Showing the first 14 of {analysis.detections.length} confirmed track observations. {analysis.detection_count} raw observations are stored, including low-confidence matches used internally by tracking.</small>}</div> : <div className="empty-state"><div className="empty-icon"><Activity size={22}/></div><strong>{analysis?.status === 'completed' || analysis?.status === 'partial' ? 'No objects detected' : 'No detections yet'}</strong><span>{analysis?.status === 'completed' || analysis?.status === 'partial' ? 'No objects passed the current confidence threshold in the sampled frames.' : 'Detected objects and their timestamps will appear here after a video is analysed.'}</span></div>}</section><section className="panel report-panel"><div className="panel-heading"><div><div className="section-kicker">05 / VIDEO OUTPUT</div><h2>Security assessment</h2></div><Shield size={18} className="report-shield"/></div><div className={`report-empty ${analysis?.annotated_video_url ? 'has-annotated-video' : ''}`}>{analysis?.annotated_video_url ? <div className="annotated-video-block"><video ref={annotatedVideoRef} className="annotated-video-player" src={analysis.annotated_video_url} controls playsInline preload="metadata"/><div className="annotated-video-toolbar"><span><Video size={13}/> COMPLETE CLIP · TRACKED OBJECTS</span><button type="button" onClick={() => { const player = annotatedVideoRef.current; if (player?.requestFullscreen) void player.requestFullscreen().catch(() => undefined) }}><Expand size={13}/> Full screen</button><a href={analysis.annotated_video_download_url || analysis.annotated_video_url} download><ArrowUpRight size={13}/> Download MP4</a></div></div> : analysis?.preview_url ? <button type="button" className="detection-preview-trigger" onClick={() => setPreviewOpen(true)} aria-label="View annotated detection frame full screen"><img className="detection-preview" src={analysis.preview_url} alt="Annotated object-detection frame"/><span><Expand size={13}/> View full screen</span></button> : <div className="report-orbit"><ShieldAlert size={25}/></div>}<strong>{analysis?.annotated_video_url ? 'Full annotated video' : analysis?.preview_url ? 'Annotated detection frame' : 'Annotated video not ready'}</strong><p>{analysis?.annotated_video_url ? 'The original clip is playable with confirmed tracked boxes interpolated between detected frames. ' + (analysis.summary?.annotated_tracks ?? 0) + ' stable tracks shown; a track is confirmed by one detection at ' + Math.round((analysis.summary?.annotation_confidence_threshold ?? 0.35) * 100) + '% or higher and at least ' + (analysis.summary?.annotation_min_observations ?? 2) + ' matched observations. Matched detections down to ' + Math.round((analysis.summary?.annotation_visible_confidence_threshold ?? 0.10) * 100) + '% are retained to reduce flicker. Only detector-backed matched boxes are shown; estimated boxes are disabled. Original audio is retained when present.' : analysis?.summary?.model ? analysis.summary.model + ' · ' + analysis.summary.frames_analyzed + ' sampled frames · every ' + analysis.summary.sampling_interval_seconds.toFixed(2) + 's · ByteTrack' : 'The complete annotated video will appear here after analysis.'}</p>{analysis?.summary?.annotated_video_warning && <p className="detection-footnote">Annotated video unavailable: {analysis.summary.annotated_video_warning}</p>}{analysis?.summary?.annotated_video_note && <p className="detection-footnote">{analysis.summary.annotated_video_note}</p>}{analysis?.summary?.warning && <p className="detection-footnote">{analysis.summary.warning}</p>}{classCounts.slice(0, 6).map(([name, count]) => <span className="class-count" key={name}>{name}: {count}</span>)}<span>VISION ANALYSIS · HUMAN REVIEW REQUIRED</span></div></section></div>
        <footer><span>VISION <b>·</b> BY BLACK SPACE</span><span>VIDEO INTELLIGENCE WORKSPACE <b>·</b> OBJECT DETECTION 0.3.0</span></footer>
      </div>
    </main>
    {previewOpen && analysis?.preview_url && <div className="image-lightbox" role="dialog" aria-modal="true" aria-label="Annotated detection frame" onClick={() => setPreviewOpen(false)}>
      <div className="image-lightbox-content" onClick={event => event.stopPropagation()}>
        <button type="button" className="image-lightbox-close" onClick={() => setPreviewOpen(false)} aria-label="Close full-screen image"><X size={20}/></button>
        <img src={analysis.preview_url} alt="Annotated object-detection frame enlarged"/>
        <div className="image-lightbox-caption"><strong>Annotated detection frame</strong><span>Click outside the image or press Escape to close.</span></div>
      </div>
    </div>}
  </div>
}