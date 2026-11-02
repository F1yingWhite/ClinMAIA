"""Apply already fitted parent models and thresholds without selecting new policies."""

import numpy as np


def probability(model, raw):
    values = np.asarray(raw)
    if values.ndim != 2 or values.shape[1] < 110:
        raise ValueError("Parent input must contain the 110 ordered base features")
    values = values[:, :110]
    if type(model).__module__.startswith("catboost"):
        result = model.predict_proba(values, thread_count=2)[:, 1]
    elif type(model).__name__ == "SupportedClassifier":
        values = values.copy()
        values[:, ~model.active] = np.nan
        result = model.model.predict_proba(values, thread_count=2)[:, 1]
    else:
        result = model.predict_proba(values)[:, 1]
    if result.shape != (len(values),) or not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("Parent classifier returned invalid positive probabilities")
    return result


def mask_groups(context, specification):
    observed = context[:, 4:9] > 0.5
    mask = (observed * np.array([1, 2, 4, 8, 16])).sum(1).astype(int)
    gestation = context[:, 1] > 0.5
    pulse = observed[:, 2]
    vital = mask > 0
    # Mask policies use mean count per observed channel; stratified policies below use the five-channel mean.
    count = np.expm1(context[:, 12] * 4) * 5 / np.maximum(observed.sum(1), 1)
    dense = count > specification["density_cut"] + 1e-6
    parent = _clinical_groups(vital, gestation, pulse, dense)
    leaf = mask * 4 + gestation.astype(int) * 2 + dense.astype(int)
    leaf[~vital] = 0
    return parent, leaf


def stratified_groups(context, specification):
    gestation = context[:, 1] > 0.5
    vital = context[:, 4:9].any(1)
    pulse = context[:, 6] > 0.5
    dense = np.expm1(context[:, 12] * 4) > specification["density_cut"] + 1e-6
    return _clinical_groups(vital, gestation, pulse, dense)


def _clinical_groups(vital, gestation, pulse, dense):
    groups = np.zeros(len(vital), int)
    groups[vital & ~gestation & ~pulse] = 1
    groups[vital & ~gestation & pulse] = 2
    groups[vital & gestation & ~pulse] = 3
    groups[vital & gestation & pulse & ~dense] = 4
    groups[vital & gestation & pulse & dense] = 5
    return groups


def _flatten_inputs(probabilities, context):
    probabilities, context = np.asarray(probabilities), np.asarray(context)
    if probabilities.ndim < 2 or probabilities.shape[-1] < 1 or context.shape != (*probabilities.shape[:-1], 16):
        raise ValueError("Policy probabilities and 16-column context must have matching row dimensions")
    if not np.isfinite(probabilities).all() or not np.isfinite(context).all():
        raise ValueError("Policy input contains missing or nonfinite values")
    return probabilities.shape[:-1], probabilities.reshape(-1, probabilities.shape[-1]), context.reshape(-1, 16)


def _apply_rules(rules, group_key, group, probabilities, native, thresholds, owners, covered):
    for rule in rules:
        parent = rule["parent_index"]
        threshold = rule["threshold"]
        if type(parent) is not int or not 0 <= parent < probabilities.shape[1] or not np.isfinite(threshold):
            raise ValueError("Policy contains an invalid parent index or threshold")
        selected = group == rule[group_key]
        native[selected] = probabilities[selected, parent]
        thresholds[selected] = threshold
        owners[selected] = parent
        covered[selected] = True


def mask_predict(policy, probabilities, context):
    shape, probabilities, context = _flatten_inputs(probabilities, context)
    parent, leaf = mask_groups(context, policy["spec"])
    native, thresholds = np.zeros(len(probabilities)), np.zeros(len(probabilities))
    owners, covered = np.zeros(len(probabilities), int), np.zeros(len(probabilities), bool)
    _apply_rules(policy["parent_rules"], "parent_group", parent, probabilities, native, thresholds, owners, covered)
    # Leaf rules intentionally override parent rules in the stored order.
    _apply_rules(policy["leaf_rules"], "leaf_group", leaf, probabilities, native, thresholds, owners, covered)
    if not covered.all():
        raise ValueError("Mask policy has no rule for some input rows")
    return tuple(value.reshape(shape) for value in (native >= thresholds, native, thresholds, owners))


def stratified_predict(policy, probabilities, context):
    shape, probabilities, context = _flatten_inputs(probabilities, context)
    groups = stratified_groups(context, policy["spec"])
    native, thresholds = np.zeros(len(probabilities)), np.zeros(len(probabilities))
    owners, covered = np.zeros(len(probabilities), int), np.zeros(len(probabilities), bool)
    _apply_rules(policy["policies"], "group", groups, probabilities, native, thresholds, owners, covered)
    if not covered.all():
        raise ValueError("Stratified policy has no rule for some input rows")
    return tuple(value.reshape(shape) for value in (native >= thresholds, native, thresholds, owners))
