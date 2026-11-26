# ProteinForge Studio —— 后台常驻服务启动器（Windows PowerShell）
#
# 用法：
#     powershell -ExecutionPolicy Bypass -File run_server.ps1              # 启动（默认 7860）
#     powershell -ExecutionPolicy Bypass -File run_server.ps1 -Port 8080
#     powershell -ExecutionPolicy Bypass -File run_server.ps1 -Stop       # 停止服务
#     powershell -ExecutionPolicy Bypass -File run_server.ps1 -Status     # 查看状态
#     powershell -ExecutionPolicy Bypass -File run_server.ps1 -Restart    # 重启
#
# 服务以独立进程启动，不随当前终端/会话结束而退出；
# 启动后关闭这个 PowerShell 窗口也不影响服务运行。
#
# 注意：本文件为 UTF-8 with BOM 编码（PowerShell 5 按 GBK 解析无 BOM 的 UTF-8 会导致中文乱码）。

param(
    [int]$Port = 7860,
    [string]$Host_ = "127.0.0.1",
    [switch]$Stop,
    [switch]$Status,
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$StateDir = Join-Path $Root ".run"
$PidFile = Join-Path $StateDir "server.pid"
$LogFile = Join-Path $StateDir "server.log"

function Get-ServerPid {
    if (-not (Test-Path $PidFile)) { return $null }
    $raw = (Get-Content $PidFile -Raw).Trim()
    if (-not $raw) { return $null }
    $p = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
    if ($null -eq $p) { return $null }
    return $p
}

function Get-PortOwner {
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($null -eq $c) { return $null }
    return $c[0].OwningProcess
}

if ($Status) {
    $p = Get-ServerPid
    if ($p) {
        Write-Output ("运行中  PID=" + $p.Id + "  内存=" + [math]::Round($p.WorkingSet64/1MB) + " MB")
    } else {
        Write-Output "未运行（无有效 PID 文件）"
    }
    $owner = Get-PortOwner
    Write-Output ("端口 " + $Port + " 监听: " + ($null -ne $owner))
    if (Test-Path $LogFile) {
        Write-Output "--- 日志末尾 ---"
        Get-Content $LogFile -Tail 20
    }
    exit 0
}

if ($Stop) {
    $owner = Get-PortOwner
    $p = Get-ServerPid
    if ($p) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    if ($owner) { Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue }
    if (Test-Path $PidFile) { Remove-Item $PidFile -Force }
    Start-Sleep -Seconds 1
    Write-Output "已停止"
    exit 0
}

if ($Restart) {
    $owner = Get-PortOwner
    $p = Get-ServerPid
    if ($p) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    if ($owner) { Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue }
    if (Test-Path $PidFile) { Remove-Item $PidFile -Force }
    Start-Sleep -Seconds 2
}

if (Get-PortOwner) {
    Write-Output ("端口 " + $Port + " 已被占用，请先 -Stop 或换一个 -Port")
    exit 1
}

New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
if (Test-Path $LogFile) { Remove-Item $LogFile -Force -ErrorAction SilentlyContinue }

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { Write-Output "找不到 python 命令"; exit 1 }

$argLine = '-u app.py --host ' + $Host_ + ' --port ' + $Port
# 经 cmd 转发 stdout/stderr 到日志文件
$cmdLine = 'cmd.exe /c ""' + $py + '" ' + $argLine + ' > "' + $LogFile + '" 2>&1"'

# 用 WMI 创建进程：进程完全脱离当前 shell 的作业对象，
# 启动它的终端窗口关闭后服务仍继续运行（Start-Process 会被连带终止）。
$proc = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
        -Arguments @{ CommandLine = $cmdLine; CurrentDirectory = $Root }
if ($proc.ReturnValue -ne 0) {
    Write-Output ("创建进程失败，ReturnValue=" + $proc.ReturnValue)
    exit 1
}

# 等待端口就绪，并以端口实际占用进程（python）作为 PID 记录
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    $owner = Get-PortOwner
    if ($null -ne $owner) { $ready = $true; break }
    if (-not (Get-Process -Id ([int]$proc.ProcessId) -ErrorAction SilentlyContinue)) { break }
}

if (-not $ready) {
    Write-Output "启动失败或超时，日志末尾："
    if (Test-Path $LogFile) { Get-Content $LogFile -Tail 30 }
    exit 1
}

$owner = Get-PortOwner
Set-Content -Path $PidFile -Value $owner -Encoding ascii
Write-Output ("已在后台启动，PID=" + $owner)
Write-Output ("就绪：http://" + $Host_ + ":" + $Port)
Write-Output ("日志：" + $LogFile)
