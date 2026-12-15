import type { BoundingBox } from "./mask";

export type VerdictStatus = "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE";

export interface AuditClaim {
    text: string;
    subject: string;
    relation: string;
    object: string | null;
    status: VerdictStatus;
    reason: string;
    // Keys are camel-cased by the API client (e.g. contactGapPx).
    measurements: Record<string, number | string | string[] | null>;
    thresholds: Record<string, number | boolean | null>;
    subjectId: string | null;
    objectId: string | null;
    ruleTrace: string;
}

export interface AuditProviderEntry {
    provider: string;
    status: "ok" | "error";
    error: string | null;
    description: string | null;
    claims: AuditClaim[];
}

export interface AuditInstance {
    noun: string;
    score: number;
    boundingBox: BoundingBox;
    maskRle: number[];
}

export interface AuditResponse {
    id: string;
    mode: "audit";
    providers: AuditProviderEntry[];
    instances: Record<string, AuditInstance>;
    summary: Record<VerdictStatus, number>;
    imageSize: [number, number] | null;
    availableProviders: Record<string, boolean>;
    inferenceMs: number;
    createdAt: string;
}

export interface AuditProvidersResponse {
    providers: Record<string, boolean>;
}
