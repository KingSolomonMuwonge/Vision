import { useEffect, useRef, useState } from 'react'
import { Activity, AlertTriangle, ArrowRight, CheckCircle2, Clock3, FileVideo, MapPin, Play, RefreshCw, ShieldCheck, UploadCloud, Users, Video, X } from 'lucide-react'

type Phase = 'idle' | 'ready' | 'processing' | 'complete' | 'failed'
type BehaviorJob = {
  id: string
  video_id: string
  status: string
  message: string
  progress: number
  processed_frames: number
  detection_count: number
  error?: string | null
  annotated_video_url?: string | null
}
type BehaviorEvent = {
  id: string
  category: string
  title: string
  description: string
  time_seconds: number
  end_seconds: number
  tracking_id: number | null
  class_name: string
  observation_count: number
}
type BehaviorReport = {
  job_id: string
  status: string
  summary: {
    people_observed: number
    vehicles_observed: number
    other_objects_observed: number
    maximum_people_visible: number
    movement_tracks: number
    extended_presence_tracks: number
    events_detected: number
    analysed_frames: number
    duration_seconds: number
  }
  events: BehaviorEvent[]
  activity_timeline: Array<{time_seconds:number;people_visible:number;vehicles_visible:number;objects_visible:number}>
  tracks: Array<{tracking_id:number;class_name:string;first_seen_seconds:number;last_seen_seconds:number;visible_duration_seconds:number;observations:number;average_detection_confidence:number;path_distance_frame_widths:number;movement_direction:string}>
  method: string
  limitations: string[]
}

const API_BASE = ''
const formatTime = (seconds: number) => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0')
const formatSize = (bytes: number) => bytes < 1024 * 1024 ? (bytes / 1024).toFixed(0) + ' KB' : (bytes / (1024 * 1024)).toFixed(1) + ' MB'

export default function BehaviorAnalysisWorkspace() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [phase, setPhase] = useState<Phase>('idle')
  const [progress, setProgress] = useState(0)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [job, setJob] = useState<BehaviorJob | null>(null)
  const [report, setReport] = useState<BehaviorReport | null>(null)
  const [dragging, setDragging] = useState(false)
  const [reportLoading, setReportLoading] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  const getJob = async (jobId: string, signal?: AbortSignal) => {
    const response = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(jobId), { signal })
    const payload = await response.json().catch(() => ({}))
    if (!response.ok) throw new Error(payload.detail || 'Could not retrieve the monitoring analysis.')
    return payload as BehaviorJob
  }

  const getReport = async (jobId: string, signal?: AbortSignal) => {
    setReportLoading(true)
    try {
      const response = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(jobId) + '/behavior-analysis', { signal })
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'Could not build the behavior report.')
      setReport(payload as BehaviorReport)
      setMessage('Behavior report is ready. Review each observation against the footage.')
    } finally {
      setReportLoading(false)
    }
  }

  const pollJob = async (jobId: string, controller: AbortController) => {
    while (!controller.signal.aborted) {
      const updated = await getJob(jobId, controller.signal)
      setJob(updated)
      setProgress(Math.min(99, Math.max(0, Math.round(updated.progress || 0))))
      setMessage(updated.message || 'Analysing the monitoring footage...')
      if (updated.status === 'completed' || updated.status === 'partial') {
        setProgress(100)
        await getReport(jobId, controller.signal)
        setPhase('complete')
        return
      }
      if (updated.status === 'failed') throw new Error(updated.error || updated.message || 'Behavior analysis failed.')
      await new Promise(resolve => window.setTimeout(resolve, 1400))
    }
  }

  useEffect(() => {
    const storedJobId = window.localStorage.getItem('vision_behavior_job_id')
    if (!storedJobId) return
    const controller = new AbortController()
    abortRef.current = controller
    setPhase('processing')
    setMessage('Restoring your saved behavior analysis...')
    void (async () => {
      try {
        const restored = await getJob(storedJobId, controller.signal)
        setJob(restored)
        if (restored.status === 'completed' || restored.status === 'partial') {
          setProgress(100)
          await getReport(storedJobId, controller.signal)
          setPhase('complete')
        } else if (restored.status === 'failed') {
          setPhase('failed')
          setError(restored.error || restored.message || 'The saved analysis failed.')
        } else {
          await pollJob(storedJobId, controller)
        }
      } catch (reason) {
        if (!controller.signal.aborted) {
          setPhase('failed')
          setError(reason instanceof Error ? reason.message : 'Could not restore the saved behavior analysis.')
        }
      }
    })()
    return () => controller.abort()
  }, [])

  useEffect(() => () => {
    abortRef.current?.abort()
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  const chooseFile = (picked?: File) => {
    if (!picked) return
    if (!picked.type.startsWith('video/')) { setError('Choose a video file to continue.'); return }
    if (picked.size > 50 * 1000 * 1000) { setError('Video files must be 50 MB or smaller with the current cloud storage plan.'); return }
    abortRef.current?.abort()
    if (preview) URL.revokeObjectURL(preview)
    setFile(picked)
    setPreview(URL.createObjectURL(picked))
    setPhase('ready')
    setProgress(0)
    setMessage('Monitoring footage is ready for analysis.')
    setError('')
    setJob(null)
    setReport(null)
  }

  const reset = () => {
    abortRef.current?.abort()
    abortRef.current = null
    if (preview) URL.revokeObjectURL(preview)
    setFile(null)
    setPreview('')
    setPhase('idle')
    setProgress(0)
    setMessage('')
    setError('')
    setJob(null)
    setReport(null)
    window.localStorage.removeItem('vision_behavior_job_id')
    if (inputRef.current) inputRef.current.value = ''
  }

  const startAnalysis = async () => {
    if (!file || phase === 'processing') return
    const controller = new AbortController()
    abortRef.current?.abort()
    abortRef.current = controller
    let uploadId: string | null = null
    let uploadFinalized = false
    setPhase('processing')
    setProgress(0)
    setError('')
    setReport(null)
    setJob(null)
    setMessage('Preparing a secure video upload...')
    try {
      const initResponse = await fetch(API_BASE + '/api/v1/videos/uploads', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, content_type: file.type || 'application/octet-stream', size_bytes: file.size }),
        signal: controller.signal
      })
      const initPayload = await initResponse.json().catch(() => ({}))
      if (!initResponse.ok) throw new Error(initPayload.detail || 'Could not start the video upload.')
      const session = initPayload as {upload_id:string;chunk_size:number;expected_chunks:number}
      uploadId = session.upload_id

      for (let index = 0; index < session.expected_chunks; index += 1) {
        const start = index * session.chunk_size
        const chunk = file.slice(start, Math.min(file.size, start + session.chunk_size))
        let uploaded = false
        let lastError = 'A video part could not be uploaded.'
        for (let attempt = 0; attempt < 4 && !uploaded; attempt += 1) {
          try {
            const response = await fetch(API_BASE + '/api/v1/videos/uploads/' + session.upload_id + '/chunks/' + index, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/octet-stream' },
              body: chunk,
              signal: controller.signal
            })
            if (response.ok) uploaded = true
            else {
              const detail = await response.json().catch(() => ({}))
              lastError = detail.detail || 'Video upload failed (' + response.status + ').'
              if (response.status < 500 && response.status !== 429) throw new Error(lastError)
            }
          } catch (reason) {
            if (controller.signal.aborted) throw reason
            lastError = reason instanceof Error ? reason.message : lastError
            if (attempt === 3) throw new Error(lastError)
          }
          if (!uploaded) await new Promise(resolve => window.setTimeout(resolve, 500 * (attempt + 1)))
        }
        if (!uploaded) throw new Error(lastError)
        setProgress(Math.round(((index + 1) / session.expected_chunks) * 35))
        setMessage('Uploading monitoring footage: ' + Math.round(((index + 1) / session.expected_chunks) * 100) + '%')
      }

      setMessage('Saving video to secure cloud storage...')
      const completeResponse = await fetch(API_BASE + '/api/v1/videos/uploads/' + session.upload_id + '/complete', {
        method: 'POST',
        signal: controller.signal
      })
      const video = await completeResponse.json().catch(() => ({}))
      if (!completeResponse.ok) throw new Error(video.detail || 'Could not finalise the video upload.')
      uploadFinalized = true
      setProgress(40)
      setMessage('Starting behavior analysis...')
      const analysisResponse = await fetch(API_BASE + '/api/v1/videos/' + encodeURIComponent(video.id) + '/analysis', {
        method: 'POST',
        signal: controller.signal
      })
      const created = await analysisResponse.json().catch(() => ({}))
      if (!analysisResponse.ok) throw new Error(created.detail || 'Could not start object tracking for behavior analysis.')
      setJob(created as BehaviorJob)
      window.localStorage.setItem('vision_behavior_job_id', created.id)
      setMessage('Tracking the people and objects in your monitoring footage...')
      await pollJob(created.id, controller)
    } catch (reason) {
      if (!controller.signal.aborted) {
        setPhase('failed')
        setError(reason instanceof Error ? reason.message : 'Behavior analysis could not be completed.')
      }
    } finally {
      if (uploadId && !uploadFinalized && !controller.signal.aborted) {
        void fetch(API_BASE + '/api/v1/videos/uploads/' + uploadId, { method: 'DELETE' }).catch(() => undefined)
      }
      if (abortRef.current === controller) abortRef.current = null
    }
  }

  const retryReport = async () => {
    if (!job) return
    setError('')
    try {
      await getReport(job.id)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not refresh the behavior report.')
    }
  }

  const maxPeople = Math.max(1, ...(report?.activity_timeline.map(item => item.people_visible) || [0]))
  const events = report?.events || []

  return <div className="behavior-workspace">
    <section className="page-heading">
      <div><div className="eyebrow"><span className="eyebrow-line"/> MONITORING INTELLIGENCE</div><h1>Behavior Analysis</h1><p>Understand visible activity, movement patterns and changes in a monitored scene.</p></div>
      <div className="heading-meta"><span className="live-indicator"/> PRIVATE WORKSPACE</div>
    </section>

    <div className="notice"><div className="notice-icon"><Activity size={17}/></div><div><strong>Understand the activity in your footage</strong><span>Vision tracks visible people and objects, then builds an evidence-led timeline of movement and presence observations.</span></div></div>

    <div className="workspace-grid">
      <section className="panel upload-panel">
        <div className="panel-heading"><div><div className="section-kicker">01 / MONITORING FOOTAGE</div><h2>Upload monitoring video</h2></div><span className="format-pill">MP4 · MOV · AVI · WEBM</span></div>
        {!file ? <div className={`dropzone ${dragging ? 'dragging' : ''}`} onDragOver={event=>{event.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={event=>{event.preventDefault();setDragging(false);chooseFile(event.dataTransfer.files[0])}} onClick={()=>inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={event=>event.key==='Enter'&&inputRef.current?.click()}>
          <input ref={inputRef} type="file" accept="video/*,.mp4,.mov,.avi,.webm" hidden onChange={event=>chooseFile(event.target.files?.[0])}/>
          <div className="upload-icon"><UploadCloud size={25}/></div><h3>Drop monitoring footage here</h3><p>or <span>browse files</span> from your computer</p><small>Maximum file size: 50 MB</small>
        </div> : <div className="selected-file"><div className="file-icon"><FileVideo size={23}/></div><div className="file-info"><strong>{file.name}</strong><span>{formatSize(file.size)} · Ready for monitoring analysis</span></div><button className="remove-file" onClick={reset} aria-label="Remove video"><X size={17}/></button></div>}
        {file && <div className="video-preview"><div className="preview-label"><span>VIDEO PREVIEW</span><span>LOCAL FILE</span></div><video ref={videoRef} src={preview} controls playsInline/><div className="video-foot"><span><CheckCircle2 size={14}/> Video loaded in browser</span><button onClick={()=>inputRef.current?.click()}>Replace video</button><input ref={inputRef} type="file" accept="video/*" hidden onChange={event=>chooseFile(event.target.files?.[0])}/></div></div>}
        <div className="upload-footer"><span><ShieldCheck size={14}/> Footage is stored in the Vision cloud bucket.</span><span>SECURE BY DESIGN</span></div>
      </section>

      <section className="panel analysis-panel">
        <div className="panel-heading"><div><div className="section-kicker">02 / SCENE ANALYSIS</div><h2>Activity monitoring</h2></div><div className="status-tag"><span className={phase==='complete'?'green-dot':''}/>{phase==='processing'?'PROCESSING':phase==='complete'?'COMPLETE':phase==='failed'?'FAILED':phase==='ready'?'READY':'STANDBY'}</div></div>
        <div className="analysis-intro"><div className="scan-illustration"><Activity size={35}/><span/></div><div><strong>Movement and presence analysis</strong><p>Track visible people and vehicles, measure their movement and highlight periods of co-presence or extended visibility.</p></div></div>
        {phase==='processing' ? <div className="progress-wrap"><div className="progress-copy"><span>{message || 'Analysing monitoring footage...'}</span><strong>{progress}%</strong></div><div className="progress-track"><i style={{width:progress+'%'}}/></div><small>{job?.processed_frames ? job.processed_frames.toLocaleString()+' frames analysed' : 'Preparing your monitoring video...'}</small></div> : <div className="ready-hint"><Clock3 size={15}/><span>{phase==='complete'?'Behavior report is ready for review.':phase==='failed'?'The last analysis did not finish. You can try again.':file?'Monitoring video is ready. Start behavior analysis when you are ready.':'Upload monitoring footage to begin.'}</span></div>}
        <button className="analyze-button" disabled={!file || phase==='processing'} onClick={startAnalysis}><Play size={16} fill="currentColor"/>{phase==='complete'?'Analyse another video':phase==='processing'?'Analysing footage...':'Start behavior analysis'}<ArrowRight size={16}/></button>
        {phase==='complete' && <div className="completion-note"><CheckCircle2 size={15}/>{message || 'Behavior analysis completed.'}</div>}
        {error && <div className="completion-note error-note"><AlertTriangle size={15}/>{error}</div>}
      </section>
    </div>

    {report && <>
      <div className="results-heading"><div><div className="section-kicker">03 / BEHAVIOR REPORT</div><h2>Scene activity overview</h2></div><button type="button" className="all-profiles-button" onClick={retryReport} disabled={reportLoading}><RefreshCw size={13}/>{reportLoading?'Refreshing...':'Refresh report'}</button></div>
      <div className="metric-grid behavior-metrics">
        <div className="metric-card"><div className="metric-icon"><Users size={17}/></div><span>People observed</span><strong>{report.summary.people_observed}</strong><small>Distinct tracked people in this clip</small></div>
        <div className="metric-card"><div className="metric-icon"><Video size={17}/></div><span>Vehicles observed</span><strong>{report.summary.vehicles_observed}</strong><small>Distinct tracked road vehicles</small></div>
        <div className="metric-card"><div className="metric-icon"><Activity size={17}/></div><span>Movement tracks</span><strong>{report.summary.movement_tracks}</strong><small>Tracks with measurable movement</small></div>
        <div className="metric-card"><div className="metric-icon amber"><Clock3 size={17}/></div><span>Activity observations</span><strong>{report.summary.events_detected}</strong><small>Events listed for human review</small></div>
      </div>

      <div className="behavior-report-grid">
        <section className="panel behavior-panel">
          <div className="panel-heading"><div><div className="section-kicker">04 / EVENT TIMELINE</div><h2>Observed activity</h2></div><span className="muted-label">{events.length} OBSERVATIONS</span></div>
          {events.length ? <div className="behavior-event-list">{events.map(event=><article className="behavior-event" key={event.id}>
            <div className="behavior-event-time">{formatTime(event.time_seconds)}{event.end_seconds>event.time_seconds+0.5?' – '+formatTime(event.end_seconds):''}</div>
            <div className="behavior-event-copy"><div><strong>{event.title}</strong><span className={'behavior-event-type '+event.category}>{event.category.replaceAll('_',' ')}</span></div><p>{event.description}</p><small>{event.tracking_id ? 'Track #'+event.tracking_id+' · ' : ''}{event.observation_count} sampled observations</small></div>
          </article>)}</div> : <div className="empty-state"><div className="empty-icon"><Activity size={22}/></div><strong>No notable movement patterns were flagged</strong><span>Vision did not find enough evidence for the current movement, extended-presence or group-presence rules in this clip.</span></div>}
        </section>

        <section className="panel behavior-panel">
          <div className="panel-heading"><div><div className="section-kicker">05 / SCENE DENSITY</div><h2>People visible over time</h2></div><span className="muted-label">PEAK {report.summary.maximum_people_visible}</span></div>
          {report.activity_timeline.length ? <div className="activity-chart" role="img" aria-label="Maximum people visible in each one-second interval">{report.activity_timeline.slice(0,60).map(item=><div className="activity-bar-column" key={item.time_seconds}><div className="activity-bar-value">{item.people_visible || ''}</div><div className="activity-bar-track"><i style={{height:Math.max(3,(item.people_visible/maxPeople)*100)+'%'}}/></div><small>{formatTime(item.time_seconds)}</small></div>)}</div> : <div className="empty-state"><span>No activity timeline is available.</span></div>}
          <div className="behavior-density-legend"><span><i/> People in view</span><span>One-second intervals · maximum simultaneous count</span></div>
        </section>
      </div>

      <section className="panel behavior-panel behavior-track-panel">
        <div className="panel-heading"><div><div className="section-kicker">06 / TRACK REGISTER</div><h2>Visible movement records</h2></div><span className="muted-label">{report.tracks.length} TRACKS</span></div>
        {report.tracks.length ? <div className="behavior-track-table-wrap"><table className="behavior-track-table"><thead><tr><th>Object</th><th>First seen</th><th>Last seen</th><th>Duration</th><th>Movement direction</th><th>Observations</th></tr></thead><tbody>{report.tracks.slice(0,60).map(track=><tr key={track.tracking_id}><td>{track.class_name} #{track.tracking_id}</td><td>{formatTime(track.first_seen_seconds)}</td><td>{formatTime(track.last_seen_seconds)}</td><td>{track.visible_duration_seconds.toFixed(1)}s</td><td>{track.movement_direction}</td><td>{track.observations}</td></tr>)}</tbody></table></div> : <div className="empty-state"><span>No tracked objects were available.</span></div>}
      </section>

      <section className="behavior-limitations"><div><ShieldCheck size={16}/><strong>Evidence and review notes</strong></div><p>{report.method}. The observations describe visible movement and presence only; they do not establish identity, intent or wrongdoing.</p>{report.limitations.map(item=><small key={item}>• {item}</small>)}</section>
      {job?.annotated_video_url && <section className="panel behavior-panel behavior-video-panel"><div className="panel-heading"><div><div className="section-kicker">07 / VIDEO EVIDENCE</div><h2>Annotated footage</h2></div><span className="muted-label">TRACKED OBJECTS</span></div><video className="annotated-video-player" src={job.annotated_video_url} controls playsInline preload="metadata"/></section>}
    </>}
    <footer><span>VISION <b>·</b> BY BLACK SPACE</span><span>BEHAVIOR ANALYSIS WORKSPACE</span></footer>
  </div>
}
