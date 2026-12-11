import { isAxiosError } from "axios";
import axiosInstance from "./axios";

export type HttpMethod = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

export type RequestReturn<T> =
  | { data: T; error?: undefined }
  | { data: null; error: { code: string; message: string } };

const FALLBACK_MESSAGE = "Gagal terhubung ke server. Coba lagi nanti.";

async function handleRequest<T>(
  method: HttpMethod,
  endpoint: string,
  body?: unknown
): Promise<RequestReturn<T>> {
  try {
    const res = await axiosInstance({ method, url: endpoint, data: body });
    return { data: res.data };
  } catch (error) {
    // the server sends user-facing text in `detail`; anything else (network error, proxy page) gets a generic message
    const detail = isAxiosError(error) ? error.response?.data?.detail : undefined;
    return {
      data: null,
      error: {
        code: isAxiosError(error) ? error.response?.status.toString() ?? "NETWORK_ERROR" : "UNKNOWN_ERROR",
        message: typeof detail === "string" ? detail : FALLBACK_MESSAGE,
      },
    };
  }
}

export default handleRequest;
