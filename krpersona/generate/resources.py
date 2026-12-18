"""Validate generation inputs before loading models or producing outputs."""
import hashlib
import json
import os


BUNDLE_FILES = frozenset({
    'models/pers_params.json', 'models/value_params.json',
    'models/health_models.pkl', 'models/labor_income_models.pkl',
    'models/kgss_models.pkl', 'models/family_models.pkl', 'models/dev_models.pkl',
    'masks/mask_class.pkl', 'masks/rule_masks.pkl',
    'census/syn_s1_H.parquet', 'census/syn_s1_P.parquet', 'census/aggregates.pkl',
})


def check_bundle(directory, selected=None):
    """Check the incoming bundle's explicit file list, sizes and MD5 checksums.

    This detects missing or changed files; it does not assess disclosure risk
    or determine whether the source providers permit publication.
    """
    manifest = json.loads((directory / 'MANIFEST.json').read_text(encoding='utf-8'))
    entries = manifest['files']
    names = [entry['file'] for entry in entries]
    if len(names) != len(BUNDLE_FILES) or set(names) != BUNDLE_FILES:
        raise ValueError('Invalid file list in bundle/MANIFEST.json.')
    selected = BUNDLE_FILES if selected is None else set(selected)
    for entry in entries:
        name = entry['file']
        if name not in selected:
            continue
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or invalid generation input: {name}')
        data = path.read_bytes()
        if len(data) != entry['bytes'] or hashlib.md5(data).hexdigest() != entry['md5']:
            raise ValueError(f'Generation input changed or corrupted: {name}')


def check_inputs(holdout=False):
    from krpersona import paths

    required = set(BUNDLE_FILES)
    if os.environ.get('KR_NO_RULE_MASKS') == '1':
        required.discard('masks/rule_masks.pkl')
    if holdout:
        required = {name.replace('syn_s1_', 'syn_s5_f0.8_') for name in required}
        required = {name.rsplit('.', 1)[0] + '_80.' + name.rsplit('.', 1)[1]
                    if name.startswith('models/') else name for name in required}
        required |= {'census/H.parquet', 'census/P.parquet'}
    missing = sorted(name for name in required if not paths.inp(*name.split('/')).is_file())
    if missing:
        hint = ('Validation requires raw data and separate 80% models.' if holdout else
                'Check out the entire repository including the bundle directory.')
        raise FileNotFoundError('Missing generation inputs: ' + ', '.join(missing) + '\n' + hint)
    bundled = {name for name in required
               if paths.inp(*name.split('/')).resolve() == paths.bundle(name).resolve()}
    if bundled:
        check_bundle(paths.bundle(), bundled)
    if not paths.graph_path().is_file() or not paths.dims_path().is_file():
        raise FileNotFoundError('Check the MatrAIx path. See README.md for setup instructions.')


if __name__ == '__main__':
    check_inputs()
    print('Verified generation inputs and MatrAIx path.')
