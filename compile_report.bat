@echo off
REM Compile LaTeX report to PDF
REM Requires: MiKTeX or TeX Live installed

echo Compiling Report.tex to PDF...
echo.

REM Run pdflatex twice (for references, table of contents, etc.)
pdflatex -interaction=nonstopmode Report.tex
if errorlevel 1 (
    echo.
    echo ERROR: First compilation failed!
    pause
    exit /b 1
)

echo.
echo Running second pass for references...
pdflatex -interaction=nonstopmode Report.tex

if errorlevel 1 (
    echo.
    echo ERROR: Second compilation failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo Compilation successful!
echo Output: Report.pdf
echo ========================================
echo.

REM Clean up auxiliary files (optional)
REM del Report.aux Report.log Report.out

pause


