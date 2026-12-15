import { useEffect, useState } from "react";
import ImageUploader from "./components/ImageUploader";
import PromptInput from "./components/PromptInput";
import ResultCanvas from "./components/ResultCanvas";
import ColorLegend from "./components/ColorLegend";
import LoadingSpinner from "./components/LoadingSpinner";
import QueryHistory from "./components/QueryHistory";
import { useQuerySubmit } from "./hooks/useQuerySubmit";
import { useQueryHistory } from "./hooks/useQueryHistory";
import ActivityList from "./components/ActivityList";
import { analyzeImage, maskGroup, auditImage, fetchAuditProviders } from "./api/endpoints";
import ClaimList from "./components/ClaimList";
import { SUBJECT_COLOR, OBJECT_COLOR } from "./utils/audit";
import type { AuditClaim, AuditResponse } from "./types/audit";
import type { MaskGroup } from "./types/mask";
import type { DiscoveryResponse, ActivityGroup } from "./types/query";
export default function App() {
    const [image, setImage] = useState<File | null>(null);
    const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
    const [sidebarOpen, setSidebarOpen] = useState(false);
    const [mode, setMode] = useState<"search" | "discover" | "audit">("search");
    const [discovery, setDiscovery] = useState<DiscoveryResponse | null>(null);
    const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null);
    const [maskedImageUrl, setMaskedImageUrl] = useState<string | null>(null);
    const [discoverLoading, setDiscoverLoading] = useState(false);
    const [maskLoading, setMaskLoading] = useState(false);
    const [discoverError, setDiscoverError] = useState<string | null>(null);
    const [availableProviders, setAvailableProviders] = useState<Record<string, boolean>>({});
    const [selectedProviders, setSelectedProviders] = useState<string[]>(["claude", "openai"]);
    const [ownClaims, setOwnClaims] = useState("");
    const [audit, setAudit] = useState<AuditResponse | null>(null);
    const [auditLoading, setAuditLoading] = useState(false);
    const [auditError, setAuditError] = useState<string | null>(null);
    const [selectedClaim, setSelectedClaim] = useState<{ key: string; claim: AuditClaim } | null>(null);
    const { submit, result, loading, error, reset } = useQuerySubmit();
    useEffect(() => {
        fetchAuditProviders()
            .then(setAvailableProviders)
            .catch(() => setAvailableProviders({}));
    }, []);
    const resetAudit = () => {
        setAudit(null);
        setAuditError(null);
        setSelectedClaim(null);
    };
    const toggleProvider = (name: string) => {
        setSelectedProviders((prev) => prev.includes(name) ? prev.filter((p) => p !== name) : [...prev, name]);
    };
    const handleAudit = async () => {
        if (!image)
            return;
        resetAudit();
        setAuditLoading(true);
        try {
            const providers = selectedProviders.filter((p) => availableProviders[p]);
            setAudit(await auditImage(image, providers, ownClaims));
        }
        catch (err) {
            setAuditError(err instanceof Error ? err.message : "Audit failed.");
        }
        finally {
            setAuditLoading(false);
        }
    };
    const auditGroups: MaskGroup[] = (() => {
        if (!audit || !selectedClaim)
            return [];
        const groups: MaskGroup[] = [];
        const add = (id: string | null, color: string) => {
            const inst = id ? audit.instances[id] : undefined;
            if (!inst)
                return;
            groups.push({
                label: inst.noun, color, attributes: [], role: color === SUBJECT_COLOR ? "primary" : "related",
                instances: [{ id: id!, boundingBox: inst.boundingBox, maskRle: inst.maskRle, confidence: inst.score }],
                matchCount: 1, avgConfidence: inst.score,
            });
        };
        add(selectedClaim.claim.subjectId, SUBJECT_COLOR);
        add(selectedClaim.claim.objectId, OBJECT_COLOR);
        return groups;
    })();
    const canAudit = !!image && !auditLoading && (selectedProviders.some((p) => availableProviders[p]) || ownClaims.trim().length > 0);
    const { history, refresh: refreshHistory } = useQueryHistory();
    const handleImageSelect = (file: File) => {
        setImage(file);
        setImagePreviewUrl(URL.createObjectURL(file));
        reset();
        setDiscovery(null);
        setMaskedImageUrl(null);
        setSelectedGroupId(null);
        setDiscoverError(null);
        resetAudit();
    };
    const handleSubmit = async (prompt: string) => {
        if (!image)
            return;
        await submit(image, prompt);
        refreshHistory();
    };
    const handleReset = () => {
        setImage(null);
        setImagePreviewUrl(null);
        reset();
        setDiscovery(null);
        setMaskedImageUrl(null);
        setSelectedGroupId(null);
        setDiscoverError(null);
        resetAudit();
    };
    const handleDescribeImage = async () => {
        if (!image)
            return;
        setDiscovery(null);
        setMaskedImageUrl(null);
        setSelectedGroupId(null);
        setDiscoverError(null);
        setDiscoverLoading(true);
        try {
            const response = await analyzeImage(image);
            setDiscovery(response);
        }
        catch (err) {
            setDiscoverError(err instanceof Error ? err.message : "Scene analysis failed.");
        }
        finally {
            setDiscoverLoading(false);
        }
    };
    const handleActivitySelect = async (group: ActivityGroup) => {
        if (!discovery)
            return;
        setSelectedGroupId(group.id);
        setMaskLoading(true);
        try {
            const result = await maskGroup(discovery.id, group.nodeIds, group.color);
            setMaskedImageUrl(result.annotatedImageUrl);
        }
        catch (err) {
            setDiscoverError(err instanceof Error ? err.message : "Masking failed.");
        }
        finally {
            setMaskLoading(false);
        }
    };
    return (<div className="app-shell">
      
      <header className="topbar">
        <div className="topbar-left">
          <span className="logo">MVQ</span>
          <span className="logo-sub">Multimodel Visual Query</span>
        </div>
        <button className="history-toggle" onClick={() => setSidebarOpen((v) => !v)} aria-label="Toggle query history">
          <HistoryIcon />
          <span>History</span>
        </button>
      </header>

      <div className="main-layout">
        
        <aside className="input-panel">
          <section className="panel-section">
            <label className="section-label">1 — Upload image</label>
            <ImageUploader onImageSelect={handleImageSelect} previewUrl={imagePreviewUrl} onClear={handleReset}/>
          </section>

          
          <div className="mode-toggle-group">
            <button className={`mode-toggle-btn${mode === "search" ? " mode-toggle-btn--active" : ""}`} onClick={() => setMode("search")}>
              Search
            </button>
            <button className={`mode-toggle-btn${mode === "discover" ? " mode-toggle-btn--active" : ""}`} onClick={() => setMode("discover")}>
              Discover
            </button>
            <button className={`mode-toggle-btn${mode === "audit" ? " mode-toggle-btn--active" : ""}`} onClick={() => setMode("audit")}>
              Prove-it
            </button>
          </div>

          {mode === "search" && (<section className="panel-section">
              <label className="section-label">2 — Describe what to find</label>
              <PromptInput onSubmit={handleSubmit} disabled={!image || loading} loading={loading}/>
            </section>)}

          {mode === "discover" && (<section className="panel-section">
              <button className="describe-image-btn" disabled={!image || loading} onClick={handleDescribeImage}>
                <DescribeImageIcon />
                Describe Image
              </button>

              {discoverLoading && (<div className="discover-loading">
                  <LoadingSpinner />
                  <p className="loading-label">Analyzing scene…</p>
                </div>)}

              {!discoverLoading && !discovery && (<p className="activities-empty">
                  Activities will appear here after describing the image.
                </p>)}

              {!discoverLoading && discovery && (<>
                  <p className="activities-count">
                    {discovery.activities.length} activit{discovery.activities.length === 1 ? "y" : "ies"} detected
                  </p>
                  <ActivityList activities={discovery.activities} selectedId={selectedGroupId} maskLoading={maskLoading} onSelect={handleActivitySelect}/>
                </>)}

              {discoverError && (<p className="activities-error">⚠ {discoverError}</p>)}
            </section>)}

          {mode === "audit" && (<section className="panel-section">
              <label className="section-label">2 — Ask VLMs, then check their claims</label>
              <div className="audit-providers">
                {["claude", "openai"].map((p) => {
                    const ok = !!availableProviders[p];
                    return (<label key={p} className={`audit-provider-toggle${ok ? "" : " audit-provider-toggle--off"}`} title={ok ? "" : `${p === "claude" ? "ANTHROPIC" : "OPENAI"}_API_KEY not set on the server`}>
                      <input type="checkbox" disabled={!ok} checked={ok && selectedProviders.includes(p)} onChange={() => toggleProvider(p)}/>
                      {p === "claude" ? "Claude" : "GPT"}{ok ? "" : " (no key)"}
                    </label>);
                })}
              </div>
              <textarea className="audit-claims-input" placeholder="Optional: type your own claims, e.g. “the cat is on the sofa”" value={ownClaims} onChange={(e) => setOwnClaims(e.target.value)}/>
              <button className="describe-image-btn" disabled={!canAudit} onClick={handleAudit}>
                <DescribeImageIcon />
                Audit image
              </button>

              {auditLoading && (<div className="discover-loading">
                  <LoadingSpinner />
                  <p className="loading-label">Asking VLMs and checking masks…</p>
                </div>)}

              {!auditLoading && !audit && !auditError && (<p className="activities-empty">
                  Each claim gets ✓ supported, ✕ contradicted, or ? unverifiable — click one to see the masks behind it.
                </p>)}

              {!auditLoading && audit && (<ClaimList audit={audit} selectedKey={selectedClaim?.key ?? null} onSelect={(key, claim) => setSelectedClaim({ key, claim })}/>)}

              {auditError && (<p className="activities-error">⚠ {auditError}</p>)}
            </section>)}

          {error && (<div className="error-banner" role="alert">
              <span>⚠ {error}</span>
            </div>)}
        </aside>

        
        <main className="canvas-panel">
          {loading && (<div className="canvas-overlay">
              <LoadingSpinner />
            </div>)}

          {!loading && !result && !imagePreviewUrl && (<div className="empty-state">
              <div className="empty-icon">
                <SearchIcon />
              </div>
              <p className="empty-title">Upload an image and describe what to find</p>
              <p className="empty-sub">
                Try: <em>"find cars that are blue and a Honda"</em>
              </p>
            </div>)}

          {mode === "audit" && imagePreviewUrl && (<ResultCanvas imageUrl={imagePreviewUrl} groups={auditGroups} isAnnotated={auditGroups.length > 0}/>)}

          {mode !== "audit" && (imagePreviewUrl || result) && !loading && (<ResultCanvas imageUrl={mode === "discover"
                ? (maskedImageUrl ?? imagePreviewUrl!)
                : result
                    ? result.annotatedImageUrl
                    : imagePreviewUrl!} groups={mode === "discover" ? [] : (result?.groups ?? [])} isAnnotated={mode === "discover" ? !!maskedImageUrl : !!result} sceneGraph={mode === "discover" ? discovery?.sceneGraph : result?.sceneGraph} relationalHints={mode === "discover" ? undefined : result?.parsedQuery.relationalHints} activityNodeIds={mode === "discover" && selectedGroupId
                ? discovery?.activities.find((a) => a.id === selectedGroupId)?.nodeIds
                : undefined}/>)}
        </main>

        
        <QueryHistory open={sidebarOpen} onClose={() => setSidebarOpen(false)} history={history}/>
      </div>
    </div>);
}
function HistoryIcon() {
    return (<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.2"/>
      <path d="M8 4.5V8l2.5 2" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round"/>
    </svg>);
}
function SearchIcon() {
    return (<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <circle cx="17" cy="17" r="10" stroke="currentColor" strokeWidth="2"/>
      <path d="M24.5 24.5L33 33" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"/>
      <path d="M12 17h10M17 12v10" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/>
    </svg>);
}
function DescribeImageIcon() {
    return (<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
      <rect x="1" y="1" width="12" height="12" rx="2" stroke="currentColor" strokeWidth="1.2"/>
      <circle cx="4.5" cy="4.5" r="1" fill="currentColor"/>
      <path d="M1 9.5l3-3 2.5 2.5L9 6l4 4.5" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round"/>
    </svg>);
}
