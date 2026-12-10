"use client";

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { Icon } from "@/components/icons";

export type GlassSelectOption = { value: string; label: string; description?: string; group?: string; keywords?: string };

type GlassSelectProps = {
  id: string;
  labelId: string;
  value: string;
  options: GlassSelectOption[];
  onChange: (value: string) => void;
  searchable?: boolean;
  searchPlaceholder?: string;
  emptyMessage?: string;
  invalid?: boolean;
  describedBy?: string;
  placeholder?: string;
};

export function GlassSelect({
  id,
  labelId,
  value,
  options,
  onChange,
  searchable = false,
  searchPlaceholder = "Search",
  emptyMessage = "No matches",
  invalid = false,
  describedBy,
  placeholder = "Select an option",
}: GlassSelectProps) {
  const listId = useId();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLUListElement | null>(null);

  const selected = options.find((option) => option.value === value);
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return options;
    return options.filter((option) => (option.label + " " + (option.group ?? "") + " " + (option.keywords ?? "")).toLowerCase().includes(needle));
  }, [options, query]);

  useEffect(() => {
    if (!open) return;
    function handlePointer(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("pointerdown", handlePointer);
    return () => document.removeEventListener("pointerdown", handlePointer);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const selectedIndex = filtered.findIndex((option) => option.value === value);
    setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);
    if (searchable) searchRef.current?.focus();
    else listRef.current?.focus();
    // Only reposition when the popup opens; typing keeps its own active index.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open) return;
    listRef.current?.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`)?.scrollIntoView({ block: "nearest" });
  }, [activeIndex, open]);

  function close(returnFocus = true) {
    setOpen(false);
    setQuery("");
    if (returnFocus) triggerRef.current?.focus();
  }

  function choose(option: GlassSelectOption | undefined) {
    if (!option) return;
    onChange(option.value);
    close();
  }

  function handleListKeys(event: KeyboardEvent) {
    if (event.key === "ArrowDown") { event.preventDefault(); setActiveIndex((index) => Math.min(filtered.length - 1, index + 1)); }
    else if (event.key === "ArrowUp") { event.preventDefault(); setActiveIndex((index) => Math.max(0, index - 1)); }
    else if (event.key === "Home") { event.preventDefault(); setActiveIndex(0); }
    else if (event.key === "End") { event.preventDefault(); setActiveIndex(Math.max(0, filtered.length - 1)); }
    else if (event.key === "Enter" || (event.key === " " && !searchable)) { event.preventDefault(); choose(filtered[activeIndex]); }
    else if (event.key === "Escape") { event.preventDefault(); close(); }
    else if (event.key === "Tab") close(false);
  }

  function handleTriggerKeys(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") { event.preventDefault(); setOpen(true); }
  }

  const activeId = filtered[activeIndex] ? `${id}-option-${activeIndex}` : undefined;
  let lastGroup: string | undefined;

  return (
    <div className={"glass-select" + (open ? " glass-select-open" : "")} ref={rootRef}>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        className="glass-select-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-labelledby={`${labelId} ${id}`}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        onClick={() => (open ? close() : setOpen(true))}
        onKeyDown={handleTriggerKeys}
      >
        <span className="glass-select-value">
          {selected ? <><strong>{selected.label}</strong>{selected.description && <small>{selected.description}</small>}</> : <span className="glass-select-placeholder">{placeholder}</span>}
        </span>
        <Icon name="chevron" size={16} className="glass-select-chevron" />
      </button>
      {open && (
        <div className="glass-select-popover">
          {searchable && (
            <div className="glass-select-search">
              <Icon name="search" size={15} />
              <input
                ref={searchRef}
                type="text"
                role="combobox"
                aria-expanded="true"
                aria-controls={listId}
                aria-activedescendant={activeId}
                aria-autocomplete="list"
                aria-label={searchPlaceholder}
                placeholder={searchPlaceholder}
                value={query}
                autoComplete="off"
                spellCheck={false}
                onChange={(event) => { setQuery(event.target.value); setActiveIndex(0); }}
                onKeyDown={handleListKeys}
              />
            </div>
          )}
          <ul
            ref={listRef}
            id={listId}
            role="listbox"
            className="glass-select-list"
            aria-labelledby={labelId}
            aria-activedescendant={searchable ? undefined : activeId}
            tabIndex={searchable ? -1 : 0}
            onKeyDown={searchable ? undefined : handleListKeys}
          >
            {filtered.map((option, index) => {
              const showGroup = option.group && option.group !== lastGroup;
              lastGroup = option.group;
              const isSelected = option.value === value;
              return (
                <li key={option.value} role="presentation">
                  {showGroup && <span className="glass-select-group" aria-hidden="true">{option.group}</span>}
                  <div
                    id={`${id}-option-${index}`}
                    data-index={index}
                    role="option"
                    aria-selected={isSelected}
                    className={"glass-select-option" + (index === activeIndex ? " glass-select-option-active" : "") + (isSelected ? " glass-select-option-selected" : "")}
                    onPointerMove={() => setActiveIndex(index)}
                    onClick={() => choose(option)}
                  >
                    <span><strong>{option.label}</strong>{option.description && <small>{option.description}</small>}</span>
                    {isSelected && <Icon name="check" size={16} />}
                  </div>
                </li>
              );
            })}
            {!filtered.length && <li className="glass-select-empty" role="presentation">{emptyMessage}</li>}
          </ul>
        </div>
      )}
    </div>
  );
}
