import axios from "axios";

/**
 * Checks if an error is an Axios cancel / AbortError.
 */
export function isAbortError(err: unknown): boolean {
  if (axios.isCancel(err)) {
    return true;
  }
  if (err && typeof err === "object") {
    const code = (err as { code?: string }).code;
    const name = (err as { name?: string }).name;
    if (code === "ERR_CANCELED" || name === "AbortError" || name === "CanceledError") {
      return true;
    }
  }
  return false;
}

/**
 * Extracts a readable error message from an unknown error, handling FastAPI detail formats and Axios errors.
 */
export function getErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail)) {
      // Pydantic validation error array: e.g. [{ msg: "field required" }]
      const msgs = detail
        .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : JSON.stringify(item)))
        .filter(Boolean);
      if (msgs.length > 0) {
        return msgs.join("; ");
      }
    }
    if (err.message) {
      return err.message;
    }
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  if (typeof err === "string" && err) {
    return err;
  }
  return "Request failed";
}
