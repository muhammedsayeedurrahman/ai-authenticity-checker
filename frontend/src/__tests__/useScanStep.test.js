import { describe, it, expect, vi, afterEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import useScanStep from '../hooks/useScanStep';

describe('useScanStep', () => {
  afterEach(() => vi.useRealTimers());

  it('stays at 0 while idle', () => {
    vi.useFakeTimers();
    const { result } = renderHook(() => useScanStep(false, 4, 1000));
    act(() => vi.advanceTimersByTime(5000));
    expect(result.current).toBe(0);
  });

  it('advances every interval and wraps at stepCount', () => {
    vi.useFakeTimers();
    const { result } = renderHook(() => useScanStep(true, 3, 1000));
    act(() => vi.advanceTimersByTime(1000));
    expect(result.current).toBe(1);
    act(() => vi.advanceTimersByTime(2000));
    expect(result.current).toBe(0);
  });

  it('resets to 0 when analysis stops', () => {
    vi.useFakeTimers();
    const { result, rerender } = renderHook(
      ({ active }) => useScanStep(active, 4, 1000),
      { initialProps: { active: true } },
    );
    act(() => vi.advanceTimersByTime(2000));
    expect(result.current).toBe(2);
    rerender({ active: false });
    expect(result.current).toBe(0);
  });
});
