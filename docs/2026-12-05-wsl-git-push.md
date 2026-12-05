# WSL GitHub推送通道与fork配置

记录日期：2026-12-05。

用户反馈无法push。本地已合并远端main，工作树干净，检查待推送对象约1.12MB，最大文件为状态文档，没有将数据库、模型或原始训练数据加入Git。

实际HTTPS推送失败为GnuTLS recv error (-110)，TLS连接非正常终止。现有SSH密钥能够登录GitHub，账号为ziyouren55；向freemanhsp/jungle-nnue执行正常推送被拒绝，原文为Permission denied to ziyouren55。本机另一把id_rsa在独立身份检查中未通过GitHub公钥认证，没有新建、上传或输出私钥。

现有ziyouren55/jungle-nnue fork可读取，其main当时为ad84a37。沿用已合并PR #1的fork协作方式，仓库本地配置如下：

- origin为git@github.com:freemanhsp/jungle-nnue.git，main仍跟踪origin/main，用于读取主仓库。
- fork为git@github.com:ziyouren55/jungle-nnue.git，用于当前账号推送。
- branch.main.pushRemote=fork，push.default=current；不带远端参数的git push将当前main推到fork/main。
- pull.rebase=false，保留正常merge与原冻结提交身份。

上述配置只作用于本仓库，不改变其他仓库或SSH全局设置。先从origin同步最新main，再正常推送fork；不强推。GitHub主仓库写入权限仍由其所有者控制，本次配置没有赋予ziyouren55主仓库写权限。

日常在本项目目录运行git pull获取主仓库更新，git push保存到fork。不要用git push origin main，否则仍会触及主仓库写权限限制。主仓库通过[比较与创建PR页面](https://github.com/freemanhsp/jungle-nnue/compare/main...ziyouren55:main)合入fork更新，当前本地ahead计数是相对主仓库，不表示fork推送失败。

用户随后明确允许推送到ziyouren55 fork，实际普通推送成功，fork/main从ad84a37快进到881acc3；本地CUDA实现、完成记录、BrainKing审查及主分支合并均已保存到该fork。主仓库尚未合入这些提交，仍须通过PR更新。本条完成记录随后另行提交并正常推送，不强推。

BrainKing注册表交接与新标注暂缓，本轮只处理Git同步和推送。
