// Queries of the experiment page, shared by its sections and panels so they read one cache.

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, queryKeys, type Analysis, type ModelSummary, type Run } from "@/lib/api";
import { isActive } from "@/lib/models";

/** How often model and run lists refresh while something is queued or running. */
export const POLL_MS = 3_000;

type HasStatus = Pick<ModelSummary | Run | Analysis, "status">;

const busy = (rows?: readonly HasStatus[]) => !!rows?.some((r) => isActive(r.status)) && POLL_MS;

/** `refetchInterval` of one model or run: poll while it is queued or running. */
export const pollWhileActive = (row?: HasStatus) => busy(row ? [row] : []);

export function useExperimentData(experimentId: string) {
  return useQuery({
    queryKey: queryKeys.data(experimentId),
    queryFn: () => api.experiments.data(experimentId),
  });
}

export function useComparisons(experimentId: string) {
  return useQuery({
    queryKey: queryKeys.comparisons(experimentId),
    queryFn: () => api.experiments.comparisons(experimentId),
  });
}

export function useModels(experimentId: string) {
  return useQuery({
    queryKey: queryKeys.models(experimentId),
    queryFn: () => api.experiments.models(experimentId),
    refetchInterval: (query) => busy(query.state.data),
  });
}

export function useRuns(experimentId: string) {
  return useQuery({
    queryKey: queryKeys.runs(experimentId),
    queryFn: () => api.experiments.runs(experimentId),
    refetchInterval: (query) => busy(query.state.data),
  });
}

export function useAnalyses(experimentId: string) {
  return useQuery({
    queryKey: queryKeys.analyses(experimentId),
    queryFn: () => api.experiments.analyses(experimentId),
    refetchInterval: (query) => busy(query.state.data),
  });
}

export function useAnalysisSchema() {
  return useQuery({
    queryKey: queryKeys.analysisSchema,
    queryFn: api.analysisSchema,
    staleTime: Infinity,
  });
}

export function useCebraSchema() {
  return useQuery({
    queryKey: queryKeys.cebraSchema,
    queryFn: api.cebraSchema,
    staleTime: Infinity,
  });
}

/** After a change: refetch everything of the experiment, and the experiments list's counts. */
export function useRefreshExperiment(experimentId: string) {
  const queryClient = useQueryClient();
  return () =>
    Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.experiment(experimentId) }),
      queryClient.invalidateQueries({ queryKey: queryKeys.experiments, exact: true }),
    ]);
}
