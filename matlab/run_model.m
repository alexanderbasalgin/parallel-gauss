function run_model(datadir, B, P)
% RUN_MODEL  Прогон модели gauss_model на тестовом наборе и сравнение с A\b.
%
%   run_model                          % matlab/data, B = 16, P = 4
%   run_model('../tests/data', 64, 8)  % NumPy-набор
%
% Для каждого теста: ошибка относительно эталона, критерий HPL по невязке,
% распознана ли вырожденность, объём рассылок в MPI-версии и разбаланс
% нагрузки между P исполнителями при циклическом распределении строк.

here = fileparts(mfilename('fullpath'));
if nargin < 1, datadir = fullfile(here, 'data'); end
if nargin < 2, B = 16; end
if nargin < 3, P = 4; end

mf = fopen(fullfile(datadir, 'manifest.txt'), 'r');
C = textscan(mf, '%s %f %s %f %s', 'CommentStyle', '#');
fclose(mf);
names = C{1}; expect = C{3}; tolx = C{4};

fprintf('%-28s %6s %10s %10s %8s %12s %9s %s\n', 'тест', 'n', 'ошибка x', 'допуск', 'HPL', 'рассылки', 'разбаланс', 'итог');
nfail = 0;
for t = 1:numel(names)
    [A, b] = read_system(fullfile(datadir, [names{t} '.bin']));
    n = size(A, 1);
    [x, info] = gauss_model(A, b, B, P);
    if strcmp(expect{t}, 'singular')
        ok = info.singular;
        fprintf('%-28s %6d %10s %10s %8s %12s %9s %s\n', names{t}, n, '-', '-', '-', '-', '-', ...
                verdict(ok, sprintf('вырождена, шаг %d', info.step)));
    else
        xref = read_vector(fullfile(datadir, [names{t} '.ref.bin']));
        if info.singular
            ok = false; err = NaN; hpl = NaN;
        else
            err = max(abs(x - xref)) / max(abs(xref));
            r = max(abs(A * x - b));
            hpl = r / (max(sum(abs(A), 2)) * max(abs(x)) + max(abs(b))) / (n * eps);
            ok = err <= tolx(t) && hpl < 16;
        end
        imb = max(info.work) / max(mean(info.work), 1);
        fprintf('%-28s %6d %10.1e %10.1e %8.3f %12d %9.3f %s\n', names{t}, n, err, tolx(t), hpl, ...
                info.bcast_doubles, imb, verdict(ok, ''));
    end
    nfail = nfail + ~ok;
end
fprintf('Ошибок: %d из %d\n', nfail, numel(names));
end

function s = verdict(ok, extra)
if ok, s = 'OK'; else, s = 'FAIL'; end
if ~isempty(extra), s = [s ' (' extra ')']; end
end
