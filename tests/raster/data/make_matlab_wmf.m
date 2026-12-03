function make_matlab_wmf(outFile)
% Reference inputs and outputs of GIAnT-MATLAB's findSourcesWMF for the Python port (2026-12-02).
%   matlab -batch "addpath(genpath('/home/driessen2/slap2_processing/GIAnT-MATLAB/dependencies')); cd /home/driessen2/slap2_processing/wmf_port; make_matlab_wmf('fixtures/matlab_wmf_full.h5')"
% GIAnT-MATLAB is read-only: the function is run from an instrumented COPY (findSourcesWMF_dbg.m, written next to
% this file from the original's text) that also returns its intermediate values; its results are checked here to be
% those of the original. Every case is one HDF5 group:
%   in/actT (rows x cols x trials, single; the function is called with double(actT)), in/excludeMask (uint8),
%   in/params (attributes wmfPeakth, wmfDip, wmfDeblendth, nanThresh),
%   out/seeds (N x 2, [row col], ONE-based, subpixel), out/value, out/nTrials, out/added, out/Z, out/F, out/K, out/R,
%   dbg/zT, dbg/zA, dbg/Zh1, dbg/Zh2, dbg/Fh1, dbg/Fh2 (halves; absent with too few trials),
%   dbg/cand ([row col value] of the maxima above the threshold, strongest first), dbg/kept (after the dip test),
%   dbg/seeds_centroid (before deblending), dbg/seeds_deblend, dbg/v_deblend, dbg/added, dbg/anchor.
% MATLAB writes arrays column-major: h5py shows every array with its dimensions reversed (rows x cols x trials reads
% as trials x cols x rows). Inf and NaN are stored as such (dbg/zA is -Inf where a trial did not image a pixel).
% An empty array is not written; its size is the group attribute <name>_empty_size.
if nargin < 1, outFile = 'fixtures/matlab_wmf_full.h5'; end
here = fileparts(mfilename('fullpath'));
src = which('findSourcesWMF');
assert(~isempty(src), 'findSourcesWMF is not on the path');
writeDebugCopy(src, fullfile(here, 'findSourcesWMF_dbg.m'));
rehash;
if exist(outFile, 'file'), delete(outFile); end
P = struct('wmfPeakth', 5, 'wmfDip', 3, 'wmfDeblendth', 8, 'nanThresh', 0.33);
Pinf = P; Pinf.wmfDeblendth = Inf;
P3 = P; P3.wmfPeakth = 3;
sz = [96 96];
cases = {};

rng(0, 'twister');
src0 = gridSources();
cases{end+1} = {'isolated', simulate(sz, src0, ones(size(src0, 1), 1), 10, [1.2 1.2]), false(sz), P};

rng(1, 'twister');
act = simulate(sz, src0, ones(size(src0, 1), 1), 10, [1.2 1.2]);
[C, R] = meshgrid(1:sz(2), 1:sz(1));
act = act + 2*4*exp(-((R - 48.3).^2/(2*1.1^2) + (C - 48.6).^2/(2*3^2)));
cases{end+1} = {'elongated_no_deblend', act, false(sz), Pinf};
cases{end+1} = {'elongated', act, false(sz), P};

rng(2, 'twister');
pair = [48.3 47.2; 48.3 49.2];
act = simulate(sz, [src0; pair], [ones(size(src0, 1), 1); 2; 2], 10, [1.2 1.2]);
cases{end+1} = {'close_pair_no_deblend', act, false(sz), Pinf};
cases{end+1} = {'close_pair', act, false(sz), P};

rng(3, 'twister');
[c, r] = meshgrid(14:20:74, 14:20:74);
s = [r(:) c(:)] + [0.3 -0.2]; s = [s; s + [0 5]];
cases{end+1} = {'fallback_kernel', simulate(sz, s, 3*ones(size(s, 1), 1), 10, [0.8 1.4]), false(sz), P};

rng(4, 'twister');       % imaged islands with ragged per-trial edges, an empty trial, threshold 3
act = simulate(sz, src0, 1.5*ones(size(src0, 1), 1), 12, [1.2 1.2]);
isl = abs(R - C) < 14 | abs(R + C - 97) < 9;
for t = 1:12
    m = isl; sh = randi([-2 2], 1, 2);
    m = circshift(m, sh) & isl;
    a = act(:, :, t); a(~m) = NaN; act(:, :, t) = a;
end
act(:, :, 7) = NaN;
cases{end+1} = {'islands_nan', act, false(sz), P3};

rng(5, 'twister');       % an excluded disc over one source and beside another
act = simulate(sz, src0, ones(size(src0, 1), 1), 10, [1.2 1.2]);
ex = hypot(R - 32.3, C - 31.8) < 5 | hypot(R - 64, C - 52) < 4;
cases{end+1} = {'exclude_mask', act, ex, P};

rng(6, 'twister');       % too few trials for the halves (no deblending, no half tests)
cases{end+1} = {'three_trials', simulate(sz, src0, 2*ones(size(src0, 1), 1), 3, [1.2 1.2]), false(sz), P};

rng(7, 'twister');       % one source present in a single trial only; dense weak sources at threshold 3
act = simulate(sz, src0, ones(size(src0, 1), 1), 10, [1.2 1.2]);
act(:, :, 4) = act(:, :, 4) + 40*exp(-((R - 40.4).^2 + (C - 56.7).^2)/(2*1.2^2));
extra = [24.6 40.1; 26.9 41.8; 56.2 72.4; 58.0 70.1; 72.5 24.3];
for t = 1:10
    for k = 1:size(extra, 1)
        act(:, :, t) = act(:, :, t) + 4*(0.5 + rand)*exp(-((R - extra(k, 1)).^2 + (C - extra(k, 2)).^2)/(2*1.2^2));
    end
end
cases{end+1} = {'one_trial_and_pairs', act, false(sz), P3};

realIn = fullfile(here, 'fixtures', 'real_crop_input.h5');
if exist(realIn, 'file')
    a = double(h5read(realIn, '/actT')); m = h5read(realIn, '/excludeMask') > 0;
    cases{end+1} = {'real_crop', a, m, P3};
    Pd = P3; Pd.wmfDeblendth = Inf;
    cases{end+1} = {'real_crop_no_deblend', a, m, Pd};
end

for i = 1:numel(cases)
    [name, act, ex, p] = cases{i}{:};
    act = single(act); in = double(act);
    t0 = tic; [seeds, info] = findSourcesWMF(in, p, ex); tRun = toc(t0);
    [seeds2, info2, dbg] = findSourcesWMF_dbg(in, p, ex);
    assert(isequaln(seeds, seeds2) && isequaln(info.value, info2.value) && isequaln(info.F, info2.F), 'the instrumented copy differs in case %s', name);
    g = ['/' name];
    wr(outFile, [g '/in/actT'], act); wr(outFile, [g '/in/excludeMask'], uint8(ex));
    h5writeatt(outFile, [g '/in'], 'wmfPeakth', p.wmfPeakth); h5writeatt(outFile, [g '/in'], 'wmfDip', p.wmfDip);
    h5writeatt(outFile, [g '/in'], 'wmfDeblendth', p.wmfDeblendth); h5writeatt(outFile, [g '/in'], 'nanThresh', p.nanThresh);
    wr(outFile, [g '/out/seeds'], seeds); wr(outFile, [g '/out/value'], info.value); wr(outFile, [g '/out/nTrials'], info.nTrials);
    wr(outFile, [g '/out/added'], uint8(info.added)); wr(outFile, [g '/out/Z'], info.Z); wr(outFile, [g '/out/F'], info.F);
    wr(outFile, [g '/out/K'], info.K); wr(outFile, [g '/out/R'], info.R);
    fn = fieldnames(dbg);
    for k = 1:numel(fn)
        x = dbg.(fn{k}); if islogical(x), x = uint8(x); end
        wr(outFile, [g '/dbg/' fn{k}], x);
    end
    fprintf('%-24s %3d x %3d x %3d  seeds %3d (added %2d)  %.2f s\n', name, size(act, 1), size(act, 2), size(act, 3), size(seeds, 1), nnz(info.added), tRun);
end
h5writeatt(outFile, '/', 'matlab_source', src);
h5writeatt(outFile, '/', 'made', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
end

function wr(file, path, x)
if isempty(x)
    grp = fileparts(path); [~, nm] = fileparts(path);
    try, h5create(file, [grp '/_'], 1); catch, end
    h5writeatt(file, grp, [nm '_empty_size'], size(x));
    return
end
if numel(x) > 2000
    h5create(file, path, size(x), 'Datatype', class(x), 'ChunkSize', size(x), 'Deflate', 4);
else
    h5create(file, path, size(x), 'Datatype', class(x));
end
h5write(file, path, x);
end

function writeDebugCopy(src, dst)
s = fileread(src);
s = rep(s, 'function [seeds, info] = findSourcesWMF(actT, params, excludeMask)', ...
    sprintf('function [seeds, info, dbg] = findSourcesWMF_dbg(actT, params, excludeMask)\n%%instrumented copy made by make_matlab_wmf.m; do not edit\ndbg = struct();'));
s = rep(s, sprintf('Z = combineTrials(zT, params.nanThresh);\n[F, K, R, flt] = wmfImage(Z);'), ...
    sprintf('Z = combineTrials(zT, params.nanThresh);\n[F, K, R, flt] = wmfImage(Z);\ndbg.zT = zT; dbg.zA = zA;'));
s = rep(s, 'E = F; E(isnan(E)) = -inf;', sprintf('if useHalves, dbg.Zh1 = Zh{1}; dbg.Zh2 = Zh{2}; dbg.Fh1 = Fh{1}; dbg.Fh2 = Fh{2}; end\nE = F; E(isnan(E)) = -inf;'));
s = rep(s, '[v, o] = sort(v, ''descend''); r = r(o); c = c(o);', sprintf('[v, o] = sort(v, ''descend''); r = r(o); c = c(o);\ndbg.cand = [r c v];'));
s = rep(s, 'r = r(keep); c = c(keep); v = v(keep);', sprintf('r = r(keep); c = c(keep); v = v(keep);\ndbg.kept = [r c v];'));
s = rep(s, 'anchor = [r c]; % maxima of F, so imaged in Z', sprintf('dbg.seeds_centroid = seeds;\nanchor = [r c]; %% maxima of F, so imaged in Z'));
s = rep(s, 'ix = sub2ind([H W], round(seeds(:, 1)), round(seeds(:, 2)));', ...
    sprintf('dbg.seeds_deblend = seeds; dbg.v_deblend = v; dbg.added = added; dbg.anchor = anchor;\nix = sub2ind([H W], round(seeds(:, 1)), round(seeds(:, 2)));'));
fid = fopen(dst, 'w'); fwrite(fid, s); fclose(fid);
end

function s = rep(s, a, b)
assert(count(s, a) == 1, 'expected exactly one occurrence of: %s', a);
s = strrep(s, a, b);
end

function src = gridSources()
[c, r] = meshgrid(16:16:80, 16:16:80);
src = [r(:) c(:)] + [0.3 -0.2];
src(hypot(src(:, 1) - 48, src(:, 2) - 48) < 1, :) = [];
end

function act = simulate(sz, src, amp, nTrials, sigma)
% as TestFindSourcesWMF.simulate: row-correlated noise of unit SD plus Gaussian sources whose amplitude varies by trial
[C, R] = meshgrid(1:sz(2), 1:sz(1));
k = [1 2 1]/sqrt(6);
act = zeros([sz nTrials]);
for t = 1:nTrials
    a = conv2(randn(sz + [0 2]), k, 'valid');
    for s = 1:size(src, 1)
        g = 4*amp(s)*(0.5 + rand);
        a = a + g*exp(-((R - src(s, 1)).^2/(2*sigma(1)^2) + (C - src(s, 2)).^2/(2*sigma(2)^2)));
    end
    act(:, :, t) = a;
end
end
