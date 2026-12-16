"""Resolve focused and clicked controls across browser frames for Venus."""

import re


_FOCUSED = """() => {
    let el = document.activeElement;
    while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
    return el;
}"""
_HIT = """({x, y}) => {
    let el = document.elementFromPoint(x, y);
    while (el?.shadowRoot) {
        const inner = el.shadowRoot.elementFromPoint(x, y);
        if (!inner || inner === el) break;
        el = inner;
    }
    return el;
}"""
_CONTROL = """(el, {keyboard, includeFormState, includeAvailabilityState}) => {
    const label = node => [node.getAttribute('aria-label'),
        ...(node.labels ? Array.from(node.labels, l => l.innerText) : []),
        ...(node.getAttribute('aria-labelledby') || '').split(/\\s+/).filter(Boolean)
            .map(id => node.getRootNode().getElementById(id)?.textContent),
        node.getAttribute('placeholder'), node.name].filter(Boolean).join(' ');
    const key = node => {
        const path = [];
        while (node && node.nodeType === 1) {
            if (node.id) { path.push('#' + node.id); break; }
            const parent = node.parentNode;
            path.push(node.localName + ':' + Array.from(parent?.children || []).indexOf(node));
            node = parent?.host || parent;
        }
        return path.reverse().join('/');
    };
    const button = keyboard ? el : el.closest('button,input,a,[role="button"]') || el;
    const form = button.form || button.closest('form');
    const isSubmit = node => (node.localName === 'button' && node.type === 'submit') ||
        (node.localName === 'input' && ['submit', 'image'].includes(node.type));
    const enterInput = keyboard && form && el.localName === 'input' &&
        ['text', 'search', 'url', 'tel', 'email', 'password', 'date', 'number'].includes(el.type);
    const defaultButton = enterInput && Array.from(form.elements).find(isSubmit);
    const submit = (isSubmit(button) && !!form) || (enterInput && !defaultButton?.disabled);
    const activation = defaultButton || button;
    const activationDisabled = activation.matches(':disabled') ||
        !!activation.closest('[aria-disabled="true"]') ||
        getComputedStyle(activation).pointerEvents === 'none';
    const availabilityState = () => {
        const card = activation.closest('app-train-avl-enq');
        const state = [];
        if (card) {
            for (const node of card.querySelectorAll('div,span,td,button,[role="option"]')) {
                if (node.children.length || !/^(Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\\s+\\d{1,2}\\s+[A-Za-z]{3}$/i.test(node.textContent.trim())) continue;
                const tile = node.parentElement;
                state.push([node.textContent.trim(), ...[node, tile, tile?.parentElement].map(item => [
                    item?.getAttribute('class'), item?.getAttribute('style'),
                    item?.getAttribute('aria-selected'), item?.getAttribute('aria-pressed')])]);
            }
        }
        return state;
    };
    const editable = !el.matches(':disabled') && !el.readOnly &&
        (el.isContentEditable || el.tagName === 'TEXTAREA' ||
         (el.tagName === 'INPUT' && !['button','submit','reset','checkbox','radio','file','hidden','image'].includes(el.type)));
    const requiredField = node => node.matches('input,select,textarea') && !node.matches(':disabled') &&
        (node.required || node.getAttribute('aria-required') === 'true') &&
        !['hidden','password','checkbox','radio'].includes(node.type);
    const empty = node => node.validity.valueMissing || !String(node.value || '').trim() ||
        (node.localName === 'select' && node.selectedOptions[0]?.matches(':disabled'));
    return {
        tag: el.tagName, id: el.id, name: el.getAttribute('name'),
        role: el.getAttribute('role'), type: el.type || '',
        placeholder: el.getAttribute('placeholder'), label: label(el), editable,
        requiredEmpty: Boolean(requiredField(el) && !el.readOnly && empty(el)),
        key: key(el), checked: typeof el.checked === 'boolean' ? el.checked : null,
        ariaState: ['aria-expanded', 'aria-pressed', 'aria-selected'].map(name => button.getAttribute(name)),
        value: el.type === 'password' ? null : el.value ?? (el.isContentEditable ? el.textContent : null),
        submit: Boolean(submit), activationKey: key(activation), formKey: form ? key(form) : null,
        activationDisabled,
        availabilityState: includeAvailabilityState ? availabilityState() : null,
        search: !!form && (form.getAttribute('role') === 'search' ||
            (form.method.toLowerCase() === 'get' && !!form.querySelector('input[type=search]'))),
        activationLabel: (!activation.matches('button,a,[role=button],input[type=submit],input[type=button]') ? '' :
            activation.getAttribute('aria-label') || activation.innerText ||
            (activation.matches('input[type=submit],input[type=button]') ? activation.value : '') ||
            activation.getAttribute('title') || '').trim().slice(0, 160),
        requiredFields: form ? Array.from(form.elements).filter(requiredField).map(node => ({
            label: label(node), empty: empty(node)
        })) : [],
        formState: includeFormState ? Array.from(form?.elements ||
            el.ownerDocument.querySelectorAll('input,select,textarea'))
            .filter(node => node.matches('input,select,textarea') && !node.matches(':disabled') &&
                !['button','submit','reset','hidden','password','file','image'].includes(node.type))
            .map(node => [key(node), node.value, node.checked ?? null]) : null,
        options: el.localName === 'select' ? Array.from(el.options, (o, index) => ({
            index, text: o.text, value: o.value, disabled: o.matches(':disabled')
        })) : null
    };
}"""

_CONSEQUENTIAL = re.compile(
    r"\b(?:submit|save|send|purchase|pay|buy|book|reserve|delete|publish|transfer|withdraw)\b"
    r"|\b(?:place|confirm|complete)\s+(?:the\s+)?(?:order|booking|purchase|payment|reservation)\b",
    re.I,
)


def locate_control(page, point=None):
    """Return the frame, element handle and frame path for a hit or focus."""
    frame = getattr(page, "main_frame", None)
    path = []
    if frame is None:
        return None, None, ()
    while True:
        handle = (frame.evaluate_handle(_FOCUSED) if point is None else
                  frame.evaluate_handle(_HIT, {"x": point[0], "y": point[1]}))
        element = handle.as_element()
        if element is None:
            handle.dispose()
            return frame, None, tuple(path)
        child = element.content_frame()
        if child is None:
            return frame, element, tuple(path)
        try:
            path.append(frame.child_frames.index(child))
            if point is not None:
                point = element.evaluate("""(el, [x, y]) => {
                    const r = el.getBoundingClientRect();
                    return [(x - r.left) * el.offsetWidth / r.width - el.clientLeft,
                            (y - r.top) * el.offsetHeight / r.height - el.clientTop];
                }""", point)
        finally:
            element.dispose()
        frame = child


def read_control(page, point=None, *, include_form_state=False, include_availability_state=False):
    frame, element, path = locate_control(page, point)
    if element is None:
        return None
    try:
        state = element.evaluate(_CONTROL, {"keyboard": point is None,
                                           "includeFormState": include_form_state,
                                           "includeAvailabilityState": include_availability_state})
        state.update(framePath=path, frameUrl=frame.url, frameName=frame.name)
        state["consequential"] = bool((state["submit"] and not state["search"]) or
                                      _CONSEQUENTIAL.search(state["activationLabel"]))
        return state
    finally:
        element.dispose()
