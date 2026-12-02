function make_tests(outdir)
% MAKE_TESTS  Набор тестовых систем и эталонных решений x_ref = A\b.
%
%   make_tests                 % в папку matlab/data
%   make_tests('../tests/data_matlab')
%
% Формат файлов и manifest.txt те же, что у tests/make_tests.py, поэтому
% результаты программ на этих тестах проверяет и tests/check.py, и
% check_results.m. Структура тестов совпадает с NumPy-набором, случайные
% числа другие (генератор MATLAB). Тест режима --gen (хэш splitmix64) есть
% только в NumPy-наборе: целочисленная арифметика MATLAB насыщается, а не
% переполняется по модулю 2^64.

if nargin < 1
    outdir = fullfile(fileparts(mfilename('fullpath')), 'data');
end
if ~exist(outdir, 'dir'), mkdir(outdir); end
rng(20261202);
u = @(m, n) 2 * rand(m, n) - 1;          % равномерно в [-1, 1)

T = cell(0, 4);
T(end+1, :) = {'t01_1x1', 4, 2, 'ok'};
T(end+1, :) = {'t02_zero_pivot_2x2', [0 1; 1 0], [2; 3], 'ok'};
T(end+1, :) = {'t03_known_3x3', [2 1 -1; -3 -1 2; -2 1 2], [8; -11; -3], 'ok'};
T(end+1, :) = {'t04_small_pivot_2x2', [1e-20 1; 1 1], [1; 2], 'ok'};
T(end+1, :) = with_x('t05_identity_50', eye(50), u(50, 1));
I = eye(64);
T(end+1, :) = with_x('t06_permutation_64', I(randperm(64), :), u(64, 1));
T(end+1, :) = with_x('t07_upper_tri_100', triu(u(100, 100)) + 4 * eye(100), u(100, 1));
T(end+1, :) = with_x('t08_lower_tri_100', tril(u(100, 100)) + 4 * eye(100), u(100, 1));
M = u(200, 200);
T(end+1, :) = with_x('t09_diag_dominant_200', M + diag(sum(abs(M), 2) + 1), u(200, 1));
T(end+1, :) = with_x('t10_random_100', u(100, 100), u(100, 1));
T(end+1, :) = with_x('t11_random_257', u(257, 257), u(257, 1));
T(end+1, :) = with_x('t12_random_500', u(500, 500), u(500, 1));
T(end+1, :) = with_x('t13_random_1000', u(1000, 1000), u(1000, 1));
T(end+1, :) = with_x('t14_hilbert_10', hilb(10), ones(10, 1));
D = u(20, 20); D(8, :) = D(4, :);         % две одинаковые строки
T(end+1, :) = {'t15_singular_dup_rows_20', D, u(20, 1), 'singular'};
Z = u(8, 8); Z(:, 6) = 0;                 % нулевой столбец
T(end+1, :) = {'t16_singular_zero_col_8', Z, u(8, 1), 'singular'};
T(end+1, :) = with_x('t17_scaled_1e150_200', 1e150 * u(200, 200), u(200, 1));
T(end+1, :) = with_x('t18_scaled_1e-150_200', 1e-150 * u(200, 200), u(200, 1));
E = u(60, 60); E(:, 1) = 1; E(1:2:end, 2) = -2;   % равные кандидаты
T(end+1, :) = with_x('t19_ties_60', E, u(60, 1));

mf = fopen(fullfile(outdir, 'manifest.txt'), 'w');
fprintf(mf, '# name n expect tol_x gen\n');
for t = 1:size(T, 1)
    [name, A, b, expect] = T{t, :};
    n = size(A, 1);
    write_system(fullfile(outdir, [name '.bin']), A, b);
    tol = 0;
    if strcmp(expect, 'ok')
        xref = A \ b;
        write_vector(fullfile(outdir, [name '.ref.bin']), xref);
        tol = min(1, max(1e-12, 10 * n * cond(A) * eps));
    end
    fprintf(mf, '%s %d %s %.3e -\n', name, n, expect, tol);
    fprintf('%-28s n=%5d %-8s tol_x=%.1e\n', name, n, expect, tol);
end
fclose(mf);
fprintf('Готово: %d тестов в %s\n', size(T, 1), outdir);
end

function row = with_x(name, A, x)
row = {name, A, A * x, 'ok'};
end
