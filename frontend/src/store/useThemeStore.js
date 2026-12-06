import { create } from 'zustand';

const STORAGE_KEY = 'proofyx-theme';

function getInitialTheme() {
  if (typeof window === 'undefined') return 'dark';
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Ignore storage errors
  }
  // Primary brand default: Dark Royal Obsidian
  return 'dark';
}

function applyThemeToDom(theme) {
  if (typeof document === 'undefined') return;
  if (theme === 'light') {
    document.documentElement.setAttribute('data-theme', 'light');
  } else {
    document.documentElement.removeAttribute('data-theme');
  }
}

const initial = getInitialTheme();
applyThemeToDom(initial);

const useThemeStore = create((set, get) => ({
  theme: initial,
  setTheme: (theme) => {
    const next = theme === 'light' ? 'light' : 'dark';
    applyThemeToDom(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage errors
    }
    set({ theme: next });
  },
  toggleTheme: () => {
    const next = get().theme === 'dark' ? 'light' : 'dark';
    get().setTheme(next);
  },
}));

export default useThemeStore;
