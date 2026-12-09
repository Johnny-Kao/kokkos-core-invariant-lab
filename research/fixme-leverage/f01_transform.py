from pathlib import Path
root=Path("kokkos-source")
p=root/"core/src/View/Kokkos_ViewTraits.hpp"
s=p.read_text()
start=s.index("// FIXME Ideally, we would not instantiate")
end=s.index("} /* namespace Impl */", start)
old=s[start:end]
new=old[old.index("template <typename View>"):].replace("template <typename View>","template <typename Extents>").replace("const View&, const bool","const bool").replace("View::rank()", "Extents::rank()").replace("View::rank_dynamic()", "Extents::rank_dynamic()").replace("View::static_extent(i)", "Extents::static_extent(i)")
assert new!=old and "View::" not in new
p.write_text(s[:start]+new+s[end:])
p=root/"core/src/Kokkos_View.hpp"
s=p.read_text()
old="Impl::runtime_check_rank(*this, !traits::impl_is_customized,"
assert s.count(old)==2
p.write_text(s.replace(old,"Impl::runtime_check_rank<typename base_t::extents_type>(!traits::impl_is_customized,"))
