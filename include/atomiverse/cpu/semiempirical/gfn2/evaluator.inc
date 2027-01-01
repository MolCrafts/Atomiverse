    [[nodiscard]] std::string name() const override { return "gfn2"; }

    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }
