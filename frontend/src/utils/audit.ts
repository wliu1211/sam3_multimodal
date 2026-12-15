export const SUBJECT_COLOR = "#60a5fa";
export const OBJECT_COLOR = "#fb923c";
export function claimKey(provider: string, index: number): string {
    return `${provider}:${index}`;
}
