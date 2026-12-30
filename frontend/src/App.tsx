import { useEffect, useRef, useState } from 'react'
import { Activity, AlertTriangle, ArrowUpRight, Bell, CheckCircle2, ChevronDown, Clock3, Expand, FileVideo, Fingerprint, Menu, Moon, Palette, Play, Scan, ScanSearch, Shield, Sun, UploadCloud, Waves, X } from 'lucide-react'
import BehaviorAnalysisWorkspace from './BehaviorAnalysis'

type Phase = 'idle' | 'ready' | 'processing' | 'complete'
type Theme = 'light' | 'dark' | 'lavender' | 'ocean'

type DetectionItem = { frame_number: number; timestamp_seconds: number; tracking_id?: number | null; class_tracking_id?: number | null; class_id: number; class_name: string; confidence: number; x1: number; y1: number; x2: number; y2: number }
type IdentityPathPoint = { frame_number: number; timestamp_seconds: number; x: number; y: number; box_width: number; box_height: number }
type ObjectSearchResult = { tracking_id: number; object_id: string; class_name: string; class_tracking_id: number; identity_status: 'verified' | 'provisional'; similarity_score: number; best_timestamp_seconds: number; best_frame_number: number; sample_count: number; thumbnail_url?: string | null; match_clip_url?: string | null; clip_duration_seconds?: number; clip_start_seconds?: number; clip_end_seconds?: number; clip_warning?: string }
type ObjectIdentity = { tracking_id: number; object_id: string; tracklet_count: number; tracklet_ids: number[]; identity_confidence: number; identity_method: string; identity_status?: 'verified' | 'provisional'; class_id: number; class_name: string; class_tracking_id: number; first_seen_seconds: number; last_seen_seconds: number; first_seen_frame: number; last_seen_frame: number; observation_count: number; average_confidence: number; dominant_color: string; color_consistency: number; shape_description: string; aspect_ratio: number; relative_size_percent: number; relative_size_label: string; visual_summary: string; vehicle_make?: string | null; vehicle_model?: string | null; vehicle_make_confidence?: number; vehicle_model_confidence?: number; vehicle_make_consistency?: number; vehicle_model_consistency?: number; vehicle_recognition_model?: string | null; sample_frame_number: number; thumbnail_url?: string | null; path: IdentityPathPoint[]; identification_scope: string; limitations: string[] }
const formatTimestamp = (seconds: number) => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0')
type AnalysisJob = {
  id: string; video_id: string; status: string; message: string; progress: number;
  processed_frames: number; total_frames: number; detection_count: number;
  duration_seconds?: number | null; model_name?: string | null; error?: string | null;
  preview_url?: string | null; annotated_video_url?: string | null; annotated_video_download_url?: string | null; detections_truncated?: boolean;
  summary?: { frames_analyzed: number; total_detections: number; objects_by_class: Record<string, number>; tracked_entities?: number; tracking_model?: string; annotated_video_frames?: number; annotated_tracks?: number; annotation_confidence_threshold?: number; annotation_visible_confidence_threshold?: number; annotation_min_observations?: number; annotated_video_warning?: string | null; annotated_video_note?: string | null; raw_tracker_ids?: number; merged_track_fragments?: number; identity_engine?: string; target_search?: { object_type: string; candidate_count: number; results: ObjectSearchResult[]; message?: string; human_review_required?: boolean } | null; identity_registry?: { mode?: string; profiles_created?: number; tracklets_compared?: number; matched_tracklets?: number; provisional_profiles?: number }; vehicle_recognition?: { name?: string; status?: string; load_attempted?: boolean; download_checksum_verified?: boolean; model_loaded?: boolean; inference_success_rate?: number; inferences?: number; inference_failures?: number; last_inference_error?: string | null; error?: string | null; sampled_vehicle_crops?: number; plate_ocr_enabled?: boolean; note?: string }; camera_motion_compensation?: { accepted_transforms?: number; last_inlier_ratio?: number }; reidentification_models?: { loaded_models?: string[]; unavailable_models?: Record<string, string> }; model: string; sampling_interval_seconds: number; warning?: string | null } | null;
  detections: DetectionItem[]; object_profiles?: ObjectIdentity[]
}
const API_BASE = ''
const formatSize = (bytes: number) => bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`

export default function App() {
  const [activeWorkspace, setActiveWorkspace] = useState<'appearance' | 'behavior'>(() => {
    try { return window.localStorage.getItem('vision_active_workspace') === 'behavior' ? 'behavior' : 'appearance' }
    catch { return 'appearance' }
  })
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
  const [activeMatchClip, setActiveMatchClip] = useState<ObjectSearchResult | null>(null)
  const [selectedIdentityTrackingId, setSelectedIdentityTrackingId] = useState<number | null>(null)
  const [referenceImage, setReferenceImage] = useState<File | null>(null)
  const [objectType, setObjectType] = useState<'person' | 'vehicle'>('person')
  const [objectSearchLoading, setObjectSearchLoading] = useState(false)
  const [objectSearchError, setObjectSearchError] = useState('')
  const [objectSearchResults, setObjectSearchResults] = useState<ObjectSearchResult[]>([])
  const [showOtherPossibleMatches, setShowOtherPossibleMatches] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const referenceImageInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const activeJobIdRef = useRef<string | null>(null)
  const pollRunRef = useRef(0)
  const pollAbortRef = useRef<AbortController | null>(null)
  const uploadAbortRef = useRef<AbortController | null>(null)
  const classCounts = Object.entries(analysis?.summary?.objects_by_class || {}).sort((a, b) => b[1] - a[1])
  const identityProfiles = analysis?.object_profiles || []
  const confirmedProfiles = identityProfiles.filter(profile => profile.identity_status === 'verified')
  const possibleProfiles = identityProfiles.filter(profile => profile.identity_status !== 'verified')
  const confirmedMatches = objectSearchResults.filter(match => match.identity_status === 'verified')
  const possibleMatches = objectSearchResults.filter(match => match.identity_status !== 'verified')
  const visibleProfiles = showOtherPossibleMatches ? [...confirmedProfiles, ...possibleProfiles] : confirmedProfiles
  const selectedIdentity = visibleProfiles.find(item => item.tracking_id === selectedIdentityTrackingId) || visibleProfiles[0]

  useEffect(() => {
    try { window.localStorage.setItem('vision_active_workspace', activeWorkspace) } catch { /* Workspace remains active for this session. */ }
  }, [activeWorkspace])

  useEffect(() => {
    document.documentElement.dataset.visionTheme = theme
    try { window.localStorage.setItem('vision_theme', theme) } catch { /* Theme remains active for this session. */ }
  }, [theme])

  useEffect(() => {
    // A new workspace visit starts empty. Do not resurrect a previous upload or analysis.
    try {
      window.localStorage.removeItem('vision_active_job_id')
      window.localStorage.removeItem('vision_latest_job_id')
      window.localStorage.removeItem('vision_behavior_job_id')
    } catch { /* The workspace still starts fresh for this session. */ }
  }, [])

  useEffect(() => () => {
    pollRunRef.current += 1
    pollAbortRef.current?.abort()
    uploadAbortRef.current?.abort()
    if (preview) URL.revokeObjectURL(preview)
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

  useEffect(() => {
    const supportsFinePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (!supportsFinePointer || prefersReducedMotion) return

    const cardSelector = '.panel, .metric-card, .identity-card, .object-search-result, .notice, .dropzone, .selected-file, .analysis-intro, .identity-detail, .identity-fact, .identity-route, .report-empty, .system-card, .behavior-event, .empty-state, .behavior-track-table-wrap, .behavior-limitations, .activity-chart'
    let activeCard: HTMLElement | null = null

    const clearCard = (card: HTMLElement | null) => {
      if (!card) return
      card.removeAttribute('data-pointer-active')
      card.style.removeProperty('--pointer-x')
      card.style.removeProperty('--pointer-y')
      card.style.removeProperty('--magnet-x')
      card.style.removeProperty('--magnet-y')
      card.style.removeProperty('--tilt-x')
      card.style.removeProperty('--tilt-y')
    }

    const clearActiveCard = () => {
      clearCard(activeCard)
      activeCard = null
    }

    const handlePointerMove = (event: PointerEvent) => {
      if (event.pointerType !== 'mouse') return

      const card = event.target instanceof Element
        ? event.target.closest<HTMLElement>(cardSelector)
        : null

      if (!card) {
        clearActiveCard()
        return
      }

      if (activeCard !== card) {
        clearCard(activeCard)
        activeCard = card
        card.classList.add('pointer-glow-card')
      }

      const bounds = card.getBoundingClientRect()
      if (!bounds.width || !bounds.height) return

      const pointerX = Math.min(100, Math.max(0, ((event.clientX - bounds.left) / bounds.width) * 100))
      const pointerY = Math.min(100, Math.max(0, ((event.clientY - bounds.top) / bounds.height) * 100))
      card.dataset.pointerActive = 'true'
      card.style.setProperty('--pointer-x', pointerX.toFixed(1) + '%')
      card.style.setProperty('--pointer-y', pointerY.toFixed(1) + '%')

      if (card.matches('.identity-card')) {
        const offsetX = Math.max(-1, Math.min(1, (event.clientX - bounds.left - bounds.width / 2) / (bounds.width / 2)))
        const offsetY = Math.max(-1, Math.min(1, (event.clientY - bounds.top - bounds.height / 2) / (bounds.height / 2)))
        card.style.setProperty('--magnet-x', (offsetX * 5.5).toFixed(2) + 'px')
        card.style.setProperty('--magnet-y', (offsetY * 5.5).toFixed(2) + 'px')
        card.style.setProperty('--tilt-x', (-offsetY * 3.2).toFixed(2) + 'deg')
        card.style.setProperty('--tilt-y', (offsetX * 3.2).toFixed(2) + 'deg')
      }
    }

    window.addEventListener('pointermove', handlePointerMove, { passive: true })
    window.addEventListener('blur', clearActiveCard)
    window.addEventListener('pointerleave', clearActiveCard)

    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('blur', clearActiveCard)
      window.removeEventListener('pointerleave', clearActiveCard)
      clearActiveCard()
    }
  }, [])

  useEffect(() => {
    if (!activeMatchClip) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setActiveMatchClip(null)
    }
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    window.addEventListener('keydown', handleKeyDown)
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [activeMatchClip])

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
    setShowOtherPossibleMatches(false)
    setActiveMatchClip(null)
    setObjectSearchError('')
  }

  const searchTargetInJob = async (jobId: string) => {
    if (!referenceImage || objectSearchLoading) return
    setObjectSearchLoading(true)
    setObjectSearchError('')
    setShowOtherPossibleMatches(false)
    setObjectSearchResults([])
    try {
      const response = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(jobId))
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(payload.detail || 'Vision could not retrieve the target-guided search results.')
      const matches = Array.isArray(payload.summary?.target_search?.results)
        ? payload.summary.target_search.results as ObjectSearchResult[]
        : []
      const topMatches = matches.slice().sort((a, b) => b.similarity_score - a.similarity_score).slice(0, 5)
      setObjectSearchResults(topMatches)
      const firstConfirmed = topMatches.find(match => match.identity_status === 'verified')
      setSelectedIdentityTrackingId(firstConfirmed?.tracking_id ?? null)
      if (!matches.length) setObjectSearchError('No appearance candidates could be generated for this target in the analysed video.')
    } catch (error) {
      setObjectSearchError(error instanceof Error ? error.message : 'Targeted appearance search failed.')
    } finally {
      setObjectSearchLoading(false)
    }
  }

  const searchForObject = async () => {
    if (!analysis || !['completed', 'partial'].includes(analysis.status)) return
    await searchTargetInJob(analysis.id)
  }

  const chooseFile = (picked?: File) => {
    if (!picked) return
    if (!picked.type.startsWith('video/')) { alert('Please choose a video file.'); return }
    if (picked.size > 50 * 1000 * 1000) { alert('Maximum file size is 50 MB while cloud video storage is enabled.'); return }
    stopPolling()
    clearActiveJob()
    if (preview) URL.revokeObjectURL(preview)
    setFile(picked); setPreview(URL.createObjectURL(picked)); setPhase('ready'); setProgress(0); setApiError(''); setApiMessage(''); setAnalysis(null); setSelectedIdentityTrackingId(null); setActiveMatchClip(null); setObjectSearchResults([]); setShowOtherPossibleMatches(false); setObjectSearchError('')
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

      setApiMessage('Finalizing your video in cloud storage...')
      const completeResponse = await fetch(API_BASE + '/api/v1/videos/uploads/' + uploadSession.upload_id + '/complete', { method: 'POST', signal: uploadController.signal })
      if (!completeResponse.ok) {
        const detail = await completeResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not assemble uploaded video (' + completeResponse.status + ').')
      }
      const uploaded = await completeResponse.json() as { id: string; filename: string }
      uploadId = null
      setProgress(current => Math.max(current, 50))
      setApiMessage('Video received. Creating the object-detection job...')

      setApiMessage('Reference received. Starting target-guided video analysis...')
      const targetBody = new FormData()
      targetBody.append('target_image', referenceImage as File)
      targetBody.append('object_type', objectType)
      const analysisResponse = await fetch(
        API_BASE + '/api/v1/videos/' + encodeURIComponent(uploaded.id) + '/target-analysis',
        { method: 'POST', body: targetBody, signal: uploadController.signal }
      )
      if (!analysisResponse.ok) {
        const detail = await analysisResponse.json().catch(() => ({}))
        throw new Error(detail.detail || 'Could not create analysis job (' + analysisResponse.status + ').')
      }
      const created = await analysisResponse.json() as AnalysisJob
      activeJobIdRef.current = created.id
      setActiveJobId(created.id)
      window.localStorage.setItem('vision_active_job_id', created.id)
      window.localStorage.setItem('vision_latest_job_id', created.id)
      setAnalysis(created)
      const runId = ++pollRunRef.current
      await pollAnalysis(created.id, runId)
      if (referenceImage) {
        const statusResponse = await fetch(API_BASE + '/api/v1/videos/jobs/' + encodeURIComponent(created.id))
        const finalJob = statusResponse.ok ? await statusResponse.json() as AnalysisJob : null
        if (finalJob && ['completed', 'partial'].includes(finalJob.status)) await searchTargetInJob(created.id)
      }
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

  const reset = () => { stopPolling(); clearActiveJob(); window.localStorage.removeItem('vision_latest_job_id'); if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(''); setPhase('idle'); setProgress(0); setApiMessage(''); setApiError(''); setAnalysis(null); setSelectedIdentityTrackingId(null); setActiveMatchClip(null); setReferenceImage(null); setObjectSearchResults([]); setObjectSearchError(''); if (referenceImageInputRef.current) referenceImageInputRef.current.value = ''; if (inputRef.current) inputRef.current.value = '' }

  return <div className="app-shell" data-theme={theme}>
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Scan size={21}/></div><div><strong>VISION</strong><span>BY BLACK SPACE</span></div></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav>
        <button type="button" className={activeWorkspace === 'appearance' ? 'nav-item active' : 'nav-item muted'} onClick={() => { if (activeWorkspace !== 'appearance') reset(); setActiveWorkspace('appearance') }} aria-current={activeWorkspace === 'appearance' ? 'page' : undefined}><ScanSearch size={17}/> Appearance Search</button>
        <button type="button" className={activeWorkspace === 'behavior' ? 'nav-item active' : 'nav-item muted'} onClick={() => { if (activeWorkspace !== 'behavior') reset(); setActiveWorkspace('behavior') }} aria-current={activeWorkspace === 'behavior' ? 'page' : undefined}><Activity size={17}/> Behavior Analysis</button>
      </nav>
      <div className="sidebar-bottom"><div className="profile"><div className="avatar">BS</div><div><strong>Black Space</strong><small>Vision workspace</small></div><ChevronDown size={15}/></div></div>
    </aside>

    <main className="main">
      <header className="topbar">
        <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>{activeWorkspace === 'appearance' ? 'Appearance Search' : 'Behavior Analysis'}</strong></div>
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
        {activeWorkspace === 'appearance' ? <>
        <section className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> APPEARANCE SEARCH</div><h1>Appearance Search</h1><p>Find a particular person or object by visual appearance in selected footage.</p></div><div className="heading-meta"><span className="live-indicator"/> PRIVATE WORKSPACE</div></section>

        <div className="notice"><div className="notice-icon"><Activity size={17}/></div><div><strong>Ready to analyse your video</strong><span>Vision detects and tracks objects, then creates detailed profiles only for the five strongest matches to your selected target.</span></div><button aria-label="Dismiss notice"><X size={16}/></button></div>

        <section className="panel object-search-panel target-first-panel">
          <div className="panel-heading"><div><div className="section-kicker">01 / SEARCH TARGET</div><h2>What are you looking for?</h2></div><span className="sample-label">DEFINE TARGET FIRST</span></div>
          <p className="object-search-intro">Choose a clear reference image and tell Vision whether you are looking for a person or a vehicle. Upload the footage after defining your target.</p>
          <div className="object-search-controls">
            <input ref={referenceImageInputRef} type="file" accept="image/jpeg,image/png,image/webp" hidden disabled={phase === 'processing' || Boolean(activeJobId)} onChange={event => chooseReferenceImage(event.target.files?.[0])}/>
            <button type="button" className="reference-image-picker" disabled={phase === 'processing' || Boolean(activeJobId)} onClick={() => referenceImageInputRef.current?.click()}><UploadCloud size={18}/><span><strong>{referenceImage ? referenceImage.name : 'Upload target reference image'}</strong><small>{referenceImage ? formatSize(referenceImage.size) + ' · Target selected' : 'JPG, PNG or WEBP · max 15 MB'}</small></span><ArrowUpRight size={15}/></button>
            <label className="object-type-select"><span>TARGET TYPE</span><select value={objectType} disabled={phase === 'processing' || Boolean(activeJobId)} onChange={event => { setObjectType(event.target.value as 'person' | 'vehicle'); setObjectSearchResults([]); setObjectSearchError('') }}><option value="person">Person</option><option value="vehicle">Vehicle (car, bus or truck)</option></select></label>
          </div>
          {referenceImage && <div className="ready-hint"><CheckCircle2 size={15}/> Target reference is ready. Next, upload the footage you want Vision to search.</div>}
          <div className="object-search-note">Use a clear image showing the target prominently. Vision compares detected candidates against this reference. Visual similarity is not proof of identity.</div>
        </section>

        <div className="workspace-grid">
          <section className="panel upload-panel">
            <div className="panel-heading"><div><div className="section-kicker">02 / SOURCE FOOTAGE</div><h2>Upload footage to search</h2></div><span className="format-pill">MP4 · MOV · AVI · WEBM</span></div>
            {!file ? <div className={`dropzone ${dragging ? 'dragging' : ''}`} onDragOver={e=>{e.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);chooseFile(e.dataTransfer.files[0])}} onClick={()=>inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={e=>e.key==='Enter'&&inputRef.current?.click()}>
              <input ref={inputRef} type="file" accept="video/*,.mp4,.mov,.avi,.webm" hidden onChange={e=>chooseFile(e.target.files?.[0])}/>
              <div className="upload-icon"><UploadCloud size={25}/></div><h3>Drop your video here</h3><p>or <span>browse files</span> from your computer</p><small>Maximum file size: 50 MB</small>
            </div> : <div className="selected-file"><div className="file-icon"><FileVideo size={23}/></div><div className="file-info"><strong>{file.name}</strong><span>{formatSize(file.size)} · Ready to upload</span></div><button className="remove-file" onClick={reset} aria-label="Remove video"><X size={17}/></button></div>}
            {file && <div className="video-preview"><div className="preview-label"><span>VIDEO PREVIEW</span><span>LOCAL FILE</span></div><video ref={videoRef} src={preview} controls playsInline/><div className="video-foot"><span><CheckCircle2 size={14}/> Video loaded in browser</span><button onClick={()=>inputRef.current?.click()}>Replace video</button><input ref={inputRef} type="file" accept="video/*" hidden onChange={e=>chooseFile(e.target.files?.[0])}/></div></div>}
            <div className="upload-footer"><span><Shield size={14}/> Your selected video is uploaded to the Vision API when you start analysis.</span><span>SECURE BY DESIGN</span></div>
          </section>

          <section className="panel analysis-panel">
            <div className="panel-heading"><div><div className="section-kicker">03 / TARGETED SEARCH</div><h2>Find your target</h2></div><div className="status-tag"><span className={phase==='complete'?'green-dot':''}/>{analysis?.status === 'failed' ? 'FAILED' : analysis?.status === 'partial' ? 'PARTIAL' : phase==='processing'?'PROCESSING':phase==='complete'?'COMPLETE':phase==='ready'?'READY':'STANDBY'}</div></div>
            <div className="analysis-intro"><div className="scan-illustration"><Scan size={35}/><span/></div><div><strong>Video analysis</strong><p>Detect and track candidates, then compare their appearances against your selected target.</p></div></div>
            {phase==='processing' || phase==='complete' ? <div className="progress-wrap"><div className="progress-copy"><span>{phase==='complete'?'Object detection complete':apiMessage || 'Analysing your video...'}</span><strong>{progress}%</strong></div><div className="progress-track"><i style={{width:`${progress}%`}}/></div><small>{analysis?.processed_frames ? analysis.processed_frames.toLocaleString() + ' frames analysed' : 'Preparing your video...'}</small></div> : <div className="ready-hint"><Clock3 size={15}/><span>{activeJobId?'A saved job is available. Resume its status without uploading again.':file?'Video is ready. Start the targeted appearance search when you are ready.':'Choose a target reference, then upload footage to begin the search.'}</span></div>}
            <button className="analyze-button" disabled={!referenceImage || (!file && !activeJobId) || phase==='processing'} onClick={analyze}><Play size={16} fill="currentColor"/>{phase==='complete'?'Run targeted search again':'Start targeted search'}<ArrowUpRight size={16}/></button>
            {apiError && <div className="completion-note error-note"><AlertTriangle size={16}/> {apiError}</div>}{phase==='complete' && <div className="completion-note"><CheckCircle2 size={16}/> {apiMessage || 'Video uploaded and analysis job created.'}</div>}
          </section>
        </div>

        <div className="results-heading"><div><div className="section-kicker">03 / INTELLIGENCE OUTPUT</div><h2>Analysis overview</h2></div><span className="sample-label">{analysis?.status === 'completed' ? 'DETECTION RESULTS' : analysis?.status === 'partial' ? 'PARTIAL RESULTS' : analysis?.status === 'failed' ? 'ANALYSIS FAILED' : analysis?.status === 'processing' ? 'DETECTION RUNNING' : analysis?.status === 'queued' ? 'QUEUED' : activeJobId ? 'JOB SAVED' : 'AWAITING VIDEO'}</span></div>
        <div className="metric-grid"><div className="metric-card"><div className="metric-icon"><Scan size={17}/></div><span>Object detections</span><strong>{analysis?.detection_count ?? '—'}</strong><small>{analysis?.processed_frames ? 'Across ' + analysis.processed_frames.toLocaleString() + ' frames' : 'No analysis run yet'}</small></div><div className="metric-card"><div className="metric-icon"><Activity size={17}/></div><span>Unique objects</span><strong>{analysis?.summary?.tracked_entities ?? '—'}</strong><small>{analysis?.summary?.tracked_entities != null ? 'Objects found in this video' : 'No objects found yet'}</small></div><div className="metric-card"><div className="metric-icon amber"><AlertTriangle size={17}/></div><span>Classes found</span><strong>{classCounts.length || '—'}</strong><small>{classCounts.slice(0, 3).map(([name]) => name).join(', ') || 'No detections yet'}</small></div><div className="metric-card"><div className="metric-icon"><Clock3 size={17}/></div><span>Video duration</span><strong>{file && videoRef.current?.duration && Number.isFinite(videoRef.current.duration) ? `${Math.floor(videoRef.current.duration/60)}:${String(Math.floor(videoRef.current.duration%60)).padStart(2,'0')}` : '—'}</strong><small>{file?'Duration loads with preview':'No video selected'}</small></div></div>

        {(analysis?.status === 'completed' || analysis?.status === 'partial') && <section className="panel object-search-panel">
          <div className="panel-heading"><div><div className="section-kicker">04 / SEARCH OUTPUT</div><h2>Matching appearances</h2></div><span className="sample-label">{objectSearchLoading ? 'SEARCHING' : objectSearchResults.length ? 'MATCHES FOUND' : 'TARGET SEARCH'}</span></div>
          <p className="object-search-intro">Vision has compared the selected reference against tracked candidates in this footage. Review the strongest visual matches below.</p>
          {objectSearchLoading && <div className="ready-hint"><Clock3 size={15}/> Finding the closest appearances for your selected target...</div>}
          {objectSearchError && <div className="completion-note error-note"><AlertTriangle size={16}/>{objectSearchError}</div>}
          {!objectSearchLoading && !objectSearchError && !objectSearchResults.length && <div className="ready-hint"><Clock3 size={15}/> No matching appearances have been returned yet. Check the target reference and run the search again.</div>}
          {objectSearchResults.length > 0 && <div className="object-search-results">
            <div className="object-search-results-heading"><strong>{confirmedMatches.length} confirmed {confirmedMatches.length === 1 ? 'match' : 'matches'}</strong><span>Ranked by visual similarity · select a card to play its annotated clip</span></div>
            {confirmedMatches.length > 0 ? <div className="object-search-results-grid">{confirmedMatches.map(match => {
              const matchedProfile = identityProfiles.find(profile => profile.tracking_id === match.tracking_id)
              const thumbnail = matchedProfile?.thumbnail_url || match.thumbnail_url
              const rank = objectSearchResults.findIndex(result => result.tracking_id === match.tracking_id) + 1
              return <button type="button" className="object-search-result" key={match.tracking_id} onClick={() => { setSelectedIdentityTrackingId(match.tracking_id); setActiveMatchClip(match) }}>
                <div className="object-search-result-visual">
                  {thumbnail ? <img src={thumbnail} alt={match.object_id + ' confirmed matched appearance'}/> : <div className="identity-placeholder"><Fingerprint size={23}/><span>NO IMAGE</span></div>}
                  <span className="object-match-rank">#{rank}</span>
                </div>
                <span className="object-search-result-copy">
                  <strong>{match.class_name.toUpperCase()} #{match.class_tracking_id}</strong>
                  <span>{match.object_id}</span>
                  <small>Seen {formatTimestamp(match.best_timestamp_seconds)} · {Math.round(match.similarity_score * 100)}% similarity</small>
                </span>
              </button>
            })}</div> : <div className="ready-hint"><Clock3 size={15}/> No confirmed matches met the current verification criteria.</div>}
            {possibleMatches.length > 0 && <button type="button" className="other-possible-toggle" aria-expanded={showOtherPossibleMatches} onClick={() => setShowOtherPossibleMatches(value => !value)}>
              <span>{showOtherPossibleMatches ? 'Hide other possible matches' : 'Other possible matches'}</span>
              <small>{possibleMatches.length}</small>
              <ChevronDown size={14} className={showOtherPossibleMatches ? 'expanded' : ''}/>
            </button>}
            {showOtherPossibleMatches && possibleMatches.length > 0 && <div className="other-possible-section">
              <div className="other-possible-heading">Other possible matches</div>
              <div className="object-search-results-grid">{possibleMatches.map(match => {
                const matchedProfile = identityProfiles.find(profile => profile.tracking_id === match.tracking_id)
                const thumbnail = matchedProfile?.thumbnail_url || match.thumbnail_url
                const rank = objectSearchResults.findIndex(result => result.tracking_id === match.tracking_id) + 1
                return <button type="button" className="object-search-result" key={match.tracking_id} onClick={() => { setSelectedIdentityTrackingId(match.tracking_id); setActiveMatchClip(match) }}>
                  <div className="object-search-result-visual">
                    {thumbnail ? <img src={thumbnail} alt={match.object_id + ' possible matched appearance'}/> : <div className="identity-placeholder"><Fingerprint size={23}/><span>NO IMAGE</span></div>}
                    <span className="object-match-rank">#{rank}</span>
                  </div>
                  <span className="object-search-result-copy">
                    <strong>{match.class_name.toUpperCase()} #{match.class_tracking_id}</strong>
                    <span>{match.object_id}</span>
                    <small>Seen {formatTimestamp(match.best_timestamp_seconds)} · {Math.round(match.similarity_score * 100)}% similarity</small>
                  </span>
                </button>
              })}</div>
            </div>}
          </div>}
        </section>}

        {(analysis?.status === 'completed' || analysis?.status === 'partial') && <section className="panel identity-panel">
          <div className="panel-heading"><div><div className="section-kicker">05 / MATCH PROFILES</div><h2>Confirmed match profiles</h2></div><span className="identity-count">{confirmedProfiles.length} confirmed</span></div>
          {visibleProfiles.length ? <>
            <div className="identity-grid">{visibleProfiles.map(profile => <button type="button" key={profile.tracking_id} className={selectedIdentity?.tracking_id === profile.tracking_id ? 'identity-card selected' : 'identity-card'} onClick={() => { setSelectedIdentityTrackingId(profile.tracking_id); const matchClip = objectSearchResults.find(result => result.tracking_id === profile.tracking_id); if (matchClip) setActiveMatchClip(matchClip) }}>
              {profile.thumbnail_url ? <img src={profile.thumbnail_url} alt={profile.class_name + ' ' + profile.class_tracking_id + ' best observed frame'}/> : <div className="identity-placeholder"><Fingerprint size={25}/><span>NO CLEAR CROP</span></div>}
              <div className="identity-card-copy"><strong>{profile.class_name.toUpperCase()} #{profile.class_tracking_id}</strong><span>{profile.dominant_color === 'unclear' ? 'Color unclear' : profile.dominant_color} · {profile.relative_size_label}</span><small>First seen {formatTimestamp(profile.first_seen_seconds)}</small>{profile.identity_status === 'verified' && <small className="identity-status">CONFIRMED PROFILE</small>}</div>
              <ArrowUpRight size={15} className="identity-open-icon"/>
            </button>)}</div>
            {selectedIdentity && <div className="identity-detail">
              <div className="identity-detail-heading"><div><div className="section-kicker">SELECTED MATCH PROFILE</div><h3>{selectedIdentity.object_id || ('OBJ-' + String(selectedIdentity.tracking_id).padStart(4, '0'))} · {selectedIdentity.class_name.toUpperCase()} #{selectedIdentity.class_tracking_id}</h3><p>{selectedIdentity.visual_summary}</p>{selectedIdentity.identity_status === 'verified' && <small className="identity-status">CONFIRMED PROFILE</small>}</div></div>
              <div className="identity-detail-grid">
                <div className="identity-facts">
                  {(selectedIdentity.vehicle_make || selectedIdentity.vehicle_model) && <div className="identity-fact"><span>Vehicle make / model</span><strong>{[selectedIdentity.vehicle_make, selectedIdentity.vehicle_model].filter(Boolean).join(' ')}</strong></div>}
                  <div className="identity-fact"><span>Visible color</span><strong>{selectedIdentity.dominant_color === 'unclear' ? 'Unclear' : selectedIdentity.dominant_color}</strong></div>
                  <div className="identity-fact"><span>Relative size</span><strong>{selectedIdentity.relative_size_label}</strong></div>
                  <div className="identity-fact"><span>First seen</span><strong>{formatTimestamp(selectedIdentity.first_seen_seconds)}</strong></div>
                  <div className="identity-fact"><span>Last seen</span><strong>{formatTimestamp(selectedIdentity.last_seen_seconds)}</strong></div>
                </div>
                <div className="identity-route"><div className="section-kicker">MOVEMENT THROUGH CAMERA VIEW</div><svg viewBox="0 0 100 100" role="img" aria-label="Object centre-position trail within the video frame"><rect x="1" y="1" width="98" height="98" rx="5"/><polyline points={selectedIdentity.path.map(point => (point.x * 100) + ',' + (point.y * 100)).join(' ')}/>{selectedIdentity.path.length > 0 && <><circle cx={selectedIdentity.path[0].x * 100} cy={selectedIdentity.path[0].y * 100} r="2.7" className="route-start"/><circle cx={selectedIdentity.path[selectedIdentity.path.length - 1].x * 100} cy={selectedIdentity.path[selectedIdentity.path.length - 1].y * 100} r="2.7" className="route-end"/></>}</svg><div className="route-legend"><span>START</span><span>Movement path</span><span>END</span></div><p>Approximate movement within the camera view.</p></div>
              </div>
              <div className="identity-caveat"><strong>Review note</strong><span>Profiles are created only for the five highest-ranked matches to your selected target. Similar-looking objects may still be difficult to distinguish.</span></div>
            </div>}
          </> : <div className="identity-empty"><Fingerprint size={22}/><strong>No confirmed match profiles yet</strong><span>Confirmed profiles will appear here when the evidence meets the verification criteria. Use “Other possible matches” above to review less-certain candidates.</span></div>}
        </section>}

        <div className="bottom-grid match-activity-grid">
          <section className="panel timeline-panel">
            <div className="panel-heading">
              <div><div className="section-kicker">06 / EVENT ACTIVITY</div><h2>Object activity</h2></div>
              <span className="muted-label">RECORDED SIGHTINGS</span>
            </div>
            {analysis?.detections?.length ? (
              <div className="detection-list">
                {analysis.detections.slice(0, 14).map((item, index) => (
                  <div className="detection-row" key={item.frame_number + '-' + index}>
                    <div>
                      <strong>{item.class_name.toUpperCase()} #{item.class_tracking_id ?? item.tracking_id ?? '—'}</strong>
                      <small>Seen at {formatTimestamp(item.timestamp_seconds)}</small>
                    </div>
                  </div>
                ))}
                {analysis.detections.length > 14 && <small className="detection-footnote">Showing the first 14 object sightings.</small>}
              </div>
            ) : (
              <div className="empty-state">
                <div className="empty-icon"><Activity size={22}/></div>
                <strong>{analysis?.status === 'completed' || analysis?.status === 'partial' ? 'No objects detected' : 'No detections yet'}</strong>
                <span>{analysis?.status === 'completed' || analysis?.status === 'partial' ? 'No clear objects were found in this video.' : 'Detected objects and their timestamps will appear here after a video is analysed.'}</span>
              </div>
            )}
          </section>
        </div>
        <footer><span>VISION <b>·</b> BY BLACK SPACE</span><span>APPEARANCE SEARCH WORKSPACE</span></footer>
        </> : <BehaviorAnalysisWorkspace/>}
      </div>
    </main>
    {previewOpen && analysis?.preview_url && <div className="image-lightbox" role="dialog" aria-modal="true" aria-label="Annotated detection frame" onClick={() => setPreviewOpen(false)}>
      <div className="image-lightbox-content" onClick={event => event.stopPropagation()}>
        <button type="button" className="image-lightbox-close" onClick={() => setPreviewOpen(false)} aria-label="Close full-screen image"><X size={20}/></button>
        <img src={analysis.preview_url} alt="Annotated object-detection frame enlarged"/>
        <div className="image-lightbox-caption"><strong>Annotated detection frame</strong><span>Click outside the image or press Escape to close.</span></div>
      </div>
    </div>}
    {activeMatchClip && <div className="match-video-lightbox" role="dialog" aria-modal="true" aria-label="Annotated appearance match clip" onClick={() => setActiveMatchClip(null)}>
      <div className="match-video-modal" onClick={event => event.stopPropagation()}>
        <button type="button" className="match-video-close" onClick={() => setActiveMatchClip(null)} aria-label="Close match video"><X size={20}/></button>
        <div className="match-video-heading">
          <span>RANKED MATCH #{Math.max(1, objectSearchResults.findIndex(item => item.tracking_id === activeMatchClip.tracking_id) + 1)} · {Math.round(activeMatchClip.similarity_score * 100)}% VISUAL SIMILARITY</span>
          <h3>{activeMatchClip.class_name.toUpperCase()} #{activeMatchClip.class_tracking_id}</h3>
          <p>{activeMatchClip.object_id} · Strongest appearance at {formatTimestamp(activeMatchClip.best_timestamp_seconds)}</p>
        </div>
        {activeMatchClip.match_clip_url
          ? <video className="match-video-player" src={activeMatchClip.match_clip_url} controls autoPlay playsInline preload="metadata"/>
          : <div className="match-video-unavailable"><FileVideo size={24}/><strong>Annotated clip unavailable</strong><span>{activeMatchClip.clip_warning || 'Vision could not create a playback clip for this match.'}</span></div>}
        <div className="match-video-footer"><span>Only this ranked match is highlighted in the clip.</span>{activeMatchClip.clip_duration_seconds ? <span>{activeMatchClip.clip_duration_seconds.toFixed(1)} seconds</span> : null}</div>
      </div>
    </div>}
  </div>
}