function nfail = check_results(datadir, outdir)
% CHECK_RESULTS  Сверка решений, полученных программами, с эталоном MATLAB.
%
%   check_results('data', '../tests/out_matlab')
%
% datadir - тесты из make_tests.m; outdir - результаты tests/run_tests.sh,
% запущенного с DATA=<datadir> OUT=<outdir> (codes.txt и *.x.bin).
% Критерии те же, что в tests/check.py:
%   ok:       код 0, ||x - x_ref||/||x_ref|| <= tol_x, HPL < 16;
%   singular: код 2.

mf = fopen(fullfile(datadir, 'manifest.txt'), 'r');
M = textscan(mf, '%s %f %s %f %s', 'CommentStyle', '#');
fclose(mf);
cf = fopen(fullfile(outdir, 'codes.txt'), 'r');
R = textscan(cf, '%s %d %s %s %d');
fclose(cf);

nfail = 0;
for i = 1:numel(R{1})
    impl = R{1}{i}; p = R{2}(i); test = R{3}{i}; mode = R{4}{i}; code = R{5}(i);
    t = find(strcmp(M{1}, test), 1);
    if strcmp(M{3}{t}, 'singular')
        ok = code == 2;
        note = sprintf('код %d', code);
    else
        xfile = fullfile(outdir, sprintf('%s_p%d_%s_%s.x.bin', impl, p, test, mode));
        if code ~= 0 || ~exist(xfile, 'file')
            ok = false;
            note = sprintf('код %d', code);
        else
            [A, b] = read_system(fullfile(datadir, [test '.bin']));
            xref = read_vector(fullfile(datadir, [test '.ref.bin']));
            x = read_vector(xfile);
            n = numel(x);
            err = max(abs(x - xref)) / max(abs(xref));
            hpl = max(abs(A * x - b)) / (max(sum(abs(A), 2)) * max(abs(x)) + max(abs(b))) / (n * eps);
            ok = err <= M{4}(t) && hpl < 16;
            note = sprintf('ошибка %.1e (допуск %.1e), HPL %.2f', err, M{4}(t), hpl);
        end
    end
    if ok, v = 'OK'; else, v = 'FAIL'; end
    fprintf('%-9s P=%-3d %-28s %-4s %-4s %s\n', impl, p, test, mode, v, note);
    nfail = nfail + ~ok;
end
fprintf('Всего: %d, ошибок: %d\n', numel(R{1}), nfail);
end
