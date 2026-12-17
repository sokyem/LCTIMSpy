import { beforeEach, describe, expect, it, vi } from "vitest";

const post = vi.fn();
const get = vi.fn();
vi.mock("../api/client", async () => {
  const real = await vi.importActual<typeof import("../api/client")>("../api/client");
  return { ...real, api: { post: (...a: unknown[]) => post(...a), get: (...a: unknown[]) => get(...a) } };
});

import { ApiError } from "../api/client";
import { useDoc } from "./docStore";
import type { Project } from "./types";

const project: Project = {
  id: "proj", name: "t", schema: 1, created: "", settings: { normalization: "none" }, notes: "",
  groups: [], peaksets: {}, conditions: [], replicates: [],
};
const status = (rev: number) => ({ open: true, rev, path: null, name: "t", dirty: false, can_undo: false, can_redo: false });

describe("edits", () => {
  beforeEach(() => {
    post.mockReset();
    get.mockReset();
    useDoc.setState({ project, status: { ...status(3), undo_label: null, redo_label: null } as never });
  });

  it("are sent again once after the document moved on meanwhile (409)", async () => {
    // A background job bumped the server to rev 4; the client still thinks 3.
    get.mockImplementation(async (url: string) => (url === "/project" ? { ...status(4), project } : { rows: [] }));
    const op = { op: "settings", value: { normalization: "median" } };
    post.mockImplementation(async (_url: string, body: { base_rev: number }) => {
      if (body.base_rev !== 4) throw new ApiError(409, "stale");
      return { ...status(5), ops: [op] };
    });
    expect(await useDoc.getState().edit([op] as never, "Change normalization")).toBe(true);
    expect(post.mock.calls.map((c) => c[1].base_rev)).toEqual([3, 4]);
    expect(useDoc.getState().status.rev).toBe(5);
    expect(useDoc.getState().project?.settings.normalization).toBe("median");
  });

  it("give up after a second conflict", async () => {
    get.mockImplementation(async (url: string) => (url === "/project" ? { ...status(4), project } : { rows: [] }));
    post.mockRejectedValue(new ApiError(409, "stale"));
    expect(await useDoc.getState().edit([{ op: "remove", id: "x" }] as never)).toBe(false);
    expect(post).toHaveBeenCalledTimes(2);
  });
});
