import * as Dialog from '@radix-ui/react-dialog';
import * as Select from '@radix-ui/react-select';
import * as ToggleGroup from '@radix-ui/react-toggle-group';
import { Check, ChevronDown, X } from 'lucide-react';
import type { ButtonHTMLAttributes, ReactNode } from 'react';

type Variant = 'primary' | 'secondary' | 'ghost';
const variants: Record<Variant, string> = {
  primary:
    'bg-gold text-ink shadow-md shadow-black/30 hover:brightness-105 active:brightness-95 disabled:opacity-50',
  secondary:
    'bg-white/10 text-felt-100 ring-1 ring-inset ring-white/20 hover:bg-white/15 active:bg-white/20 disabled:opacity-40',
  ghost: 'text-felt-100 hover:bg-white/10 disabled:opacity-40',
};

export function Button({
  variant = 'secondary',
  className = '',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      type="button"
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-xl px-4 text-sm font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gold disabled:cursor-not-allowed ${variants[variant]} ${className}`}
      {...props}
    />
  );
}

export function Panel({ className = '', children }: { className?: string; children: ReactNode }) {
  return (
    <section className={`rounded-2xl bg-black/20 p-3 ring-1 ring-white/10 ${className}`}>
      {children}
    </section>
  );
}

export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string }[];
  label: string;
}) {
  return (
    <ToggleGroup.Root
      type="single"
      value={value}
      onValueChange={(v) => v && onChange(v as T)}
      aria-label={label}
      className="inline-flex rounded-xl bg-black/25 p-1 ring-1 ring-white/10"
    >
      {options.map((o) => (
        <ToggleGroup.Item
          key={o.value}
          value={o.value}
          className="min-h-9 min-w-10 rounded-lg px-3 text-sm font-semibold text-felt-100/80 transition focus-visible:outline-2 focus-visible:outline-gold data-[state=on]:bg-felt-100 data-[state=on]:text-felt-900"
        >
          {o.label}
        </ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  );
}

export function Picker<T extends string>({
  value,
  onChange,
  options,
  label,
  testId,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; hint?: string }[];
  label: string;
  testId?: string;
}) {
  return (
    <Select.Root value={value} onValueChange={(v) => onChange(v as T)}>
      <Select.Trigger
        aria-label={label}
        data-testid={testId}
        className="inline-flex min-h-11 w-full items-center justify-between gap-2 rounded-xl bg-black/25 px-3 text-sm font-semibold ring-1 ring-white/15 focus-visible:outline-2 focus-visible:outline-gold"
      >
        <Select.Value />
        <Select.Icon>
          <ChevronDown className="size-4 opacity-70" />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          position="popper"
          sideOffset={6}
          className="z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl bg-felt-950 p-1 text-felt-100 shadow-xl ring-1 ring-white/20"
        >
          <Select.Viewport>
            {options.map((o) => (
              <Select.Item
                key={o.value}
                value={o.value}
                className="relative flex cursor-pointer flex-col rounded-lg py-2 pr-3 pl-8 text-sm outline-none select-none data-[highlighted]:bg-white/10"
              >
                <Select.ItemIndicator className="absolute top-2.5 left-2">
                  <Check className="size-4" />
                </Select.ItemIndicator>
                <Select.ItemText>{o.label}</Select.ItemText>
                {o.hint && <span className="text-xs text-felt-300">{o.hint}</span>}
              </Select.Item>
            ))}
          </Select.Viewport>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}

/** Bottom sheet on phones, centred dialog on larger screens. */
export function Sheet({
  trigger,
  title,
  description,
  children,
}: {
  trigger: ReactNode;
  title: string;
  description?: string;
  children: ReactNode;
}) {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>{trigger}</Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed inset-x-0 bottom-0 z-50 max-h-[85dvh] overflow-y-auto rounded-t-3xl bg-felt-900 p-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] text-felt-100 shadow-2xl ring-1 ring-white/15 sm:inset-auto sm:top-1/2 sm:left-1/2 sm:w-[28rem] sm:-translate-x-1/2 sm:-translate-y-1/2 sm:rounded-3xl">
          <div className="mb-3 flex items-start justify-between gap-4">
            <div>
              <Dialog.Title className="text-lg font-bold">{title}</Dialog.Title>
              {description ? (
                <Dialog.Description className="mt-1 text-sm text-felt-300">
                  {description}
                </Dialog.Description>
              ) : (
                <Dialog.Description className="sr-only">{title}</Dialog.Description>
              )}
            </div>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close"
                className="grid size-10 flex-none place-items-center rounded-full hover:bg-white/10 focus-visible:outline-2 focus-visible:outline-gold"
              >
                <X className="size-5" />
              </button>
            </Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-xs font-semibold tracking-wide text-felt-300 uppercase">{label}</span>
      {children}
    </div>
  );
}
