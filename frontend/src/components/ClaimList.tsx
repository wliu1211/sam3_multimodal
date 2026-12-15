import type { AuditClaim, AuditProviderEntry, AuditResponse, VerdictStatus } from "../types/audit";

import { SUBJECT_COLOR, OBJECT_COLOR, claimKey } from "../utils/audit";

const STATUS_META: Record<VerdictStatus, { icon: string; label: string; cls: string }> = {
    SUPPORTED: { icon: "✓", label: "Supported", cls: "claim-badge--supported" },
    CONTRADICTED: { icon: "✕", label: "Contradicted", cls: "claim-badge--contradicted" },
    UNVERIFIABLE: { icon: "?", label: "Unverifiable", cls: "claim-badge--unverifiable" },
};

const REASON_TEXT: Record<string, string> = {
    needs_depth: "needs depth — 2D masks can't tell",
    unsupported_relation: "relation not supported in v1",
    entity_not_found: "object not confidently found",
    ambiguous_geometry: "geometry is borderline",
    presence_untuned: "absence not checked until presence thresholds are tuned",
    ambiguous_presence: "weak detection",
};

const PROVIDER_NAME: Record<string, string> = { claude: "Claude", openai: "GPT", you: "Your claims" };

function formatMeasure(key: string, value: unknown): string | null {
    if (key === "margin" || key === "pairs" || value === null || value === undefined) return null;
    const label = key
        .replace(/Px$/, " (px)")
        .replace(/([A-Z])/g, " $1")
        .toLowerCase();
    if (Array.isArray(value)) return `${label}: ${value.join(", ")}`;
    if (typeof value === "number") return `${label}: ${Number.isInteger(value) ? value : value.toFixed(2)}`;
    return `${label}: ${String(value)}`;
}

interface Props {
    audit: AuditResponse;
    selectedKey: string | null;
    onSelect: (key: string, claim: AuditClaim) => void;
}

export default function ClaimList({ audit, selectedKey, onSelect }: Props) {
    const total = audit.summary.SUPPORTED + audit.summary.CONTRADICTED + audit.summary.UNVERIFIABLE;
    return (<div className="claim-list">
      <p className="claim-summary" aria-live="polite">
        <span className="claim-badge claim-badge--supported">{audit.summary.SUPPORTED} supported</span>
        <span className="claim-badge claim-badge--contradicted">{audit.summary.CONTRADICTED} contradicted</span>
        <span className="claim-badge claim-badge--unverifiable">{audit.summary.UNVERIFIABLE} unverifiable</span>
      </p>
      {total > 0 && audit.summary.UNVERIFIABLE === total && (<p className="activities-empty">
          Nothing could be checked geometrically. Try a photo with clearer, separated objects.
        </p>)}
      {audit.providers.map((entry) => (<ProviderBlock key={entry.provider} entry={entry} selectedKey={selectedKey} onSelect={onSelect}/>))}
    </div>);
}

function ProviderBlock({ entry, selectedKey, onSelect }: {
    entry: AuditProviderEntry;
    selectedKey: string | null;
    onSelect: Props["onSelect"];
}) {
    const name = PROVIDER_NAME[entry.provider] ?? entry.provider;
    return (<section className="claim-provider">
      <header className="claim-provider-header">
        <span className="claim-provider-name">{name}</span>
        {entry.status === "ok" && (<span className="claim-provider-count">
            said {entry.claims.length} thing{entry.claims.length === 1 ? "" : "s"}
          </span>)}
      </header>

      {entry.status === "error" && (<p className="activities-error">⚠ {entry.error}</p>)}

      {entry.description && (<details className="claim-description">
          <summary>What {name} said</summary>
          <p>{entry.description}</p>
        </details>)}

      {entry.status === "ok" && entry.claims.length === 0 && (<p className="activities-empty">No checkable spatial claims found.</p>)}

      <div role="list">
        {entry.claims.map((claim, i) => {
            const key = claimKey(entry.provider, i);
            const meta = STATUS_META[claim.status];
            const isSelected = key === selectedKey;
            const canShow = !!(claim.subjectId || claim.objectId);
            const details = Object.entries(claim.measurements)
                .map(([k, v]) => formatMeasure(k, v))
                .filter((s): s is string => !!s)
                .slice(0, 3);
            return (<button key={key} role="listitem" className={`claim-item${isSelected ? " claim-item--active" : ""}`} onClick={() => onSelect(key, claim)} aria-pressed={isSelected} title={claim.ruleTrace}>
              <span className={`claim-badge ${meta.cls}`} aria-label={meta.label}>{meta.icon}</span>
              <span className="claim-body">
                <span className="claim-text">{claim.text}</span>
                <span className="claim-meta">
                  {claim.subject} · {claim.relation.replace(/_/g, " ")}{claim.object ? ` · ${claim.object}` : ""}
                  {REASON_TEXT[claim.reason] ? ` — ${REASON_TEXT[claim.reason]}` : ""}
                </span>
                {isSelected && (<span className="claim-evidence">
                    {details.map((d) => <span key={d}>{d}</span>)}
                    <span className="claim-trace">{claim.ruleTrace}</span>
                    {canShow && (<span className="claim-legend">
                        <i style={{ background: SUBJECT_COLOR }}/> {claim.subject}
                        {claim.object && (<><i style={{ background: OBJECT_COLOR }}/> {claim.object}</>)}
                      </span>)}
                  </span>)}
              </span>
            </button>);
        })}
      </div>
    </section>);
}
