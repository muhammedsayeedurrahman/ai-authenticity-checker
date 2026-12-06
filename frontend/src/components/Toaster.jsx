import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { CheckCircle, AlertTriangle, Info, X } from 'lucide-react';
import useToastStore from '../store/useToastStore';

const VARIANTS = {
  success: {
    Icon: CheckCircle,
    bar: 'bg-risk-clear',
    iconClass: 'text-risk-clear',
    border: 'border-border-mid',
  },
  error: {
    Icon: AlertTriangle,
    bar: 'bg-risk-critical',
    iconClass: 'text-risk-critical',
    border: 'border-[rgba(220,38,38,0.3)]',
  },
  info: {
    Icon: Info,
    bar: 'bg-accent',
    iconClass: 'text-accent',
    border: 'border-border-mid',
  },
};

export default function Toaster() {
  const { toasts, removeToast } = useToastStore();

  return (
    <div className="fixed bottom-5 right-5 z-[100] flex flex-col gap-2 max-w-sm w-full pointer-events-none">
      <AnimatePresence>
        {toasts.map((toast) => {
          const v = VARIANTS[toast.type] || VARIANTS.info;
          const Icon = v.Icon;

          return (
            <motion.div
              key={toast.id}
              initial={{ opacity: 0, y: 12, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 6, scale: 0.98 }}
              transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              className={`pointer-events-auto relative overflow-hidden flex items-start gap-2.5 px-4 py-3 rounded-lg border bg-bg-card text-sm shadow-modal ${v.border}`}
            >
              <span className={`absolute left-0 top-0 bottom-0 w-1 ${v.bar}`} />
              <Icon size={16} className={`flex-shrink-0 mt-0.5 ${v.iconClass}`} />
              <span className="flex-1 leading-snug text-text-1 font-medium text-xs sm:text-sm">
                {toast.message}
              </span>
              <button
                onClick={() => removeToast(toast.id)}
                className="flex-shrink-0 p-0.5 rounded text-text-3 hover:text-text-1 hover:bg-bg-inset transition-colors"
                aria-label="Dismiss"
              >
                <X size={14} />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
